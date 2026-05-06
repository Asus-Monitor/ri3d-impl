"""RI3D pipeline on Modal.

Mirrors src/run_pipeline.py's stage flags but every stage runs on a Modal
L40S, fanning out across scenes via .map(). Three volumes hold persistent
state — HF weight cache, input dataset, pipeline outputs — so reruns and
stage handoffs don't re-download or re-upload anything.

Quickstart (one-time):
    modal run src/run_modal.py --seed-models       # pre-fetch HF weights
    modal run src/run_modal.py --seed-dataset      # upload local ./dataset/

Then mirror run_pipeline.py:
    modal run src/run_modal.py --prep --scene bonsai
    modal run src/run_modal.py --prep                          # all scenes
    modal run src/run_modal.py --train                         # all 3 train stages
    modal run src/run_modal.py --train-repair                  # just repair, all scenes
    modal run src/run_modal.py --optimize --scene bonsai
    modal run src/run_modal.py --prep --train --optimize --scene bonsai

Pulling artifacts back:
    modal volume get ri3d-output bonsai ./output/
"""
from pathlib import Path
import modal

GPU = "L40S"
HOURS = 60 * 60

app = modal.App("ri3d")

hf_vol = modal.Volume.from_name("ri3d-hf-cache", create_if_missing=True)
dataset_vol = modal.Volume.from_name("ri3d-dataset", create_if_missing=True)
output_vol = modal.Volume.from_name("ri3d-output", create_if_missing=True)

VOLUMES = {
    "/cache/hf": hf_vol,
    "/dataset": dataset_vol,
    "/output": output_vol,
}

# CUDA-devel base so gsplat's CUDA kernels can compile against the Ada
# (sm_89, L40S) toolchain. Set TORCH_CUDA_ARCH_LIST before pip so gsplat
# bakes the right arch at install time.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11"
    )
    .entrypoint([])
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .env({
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "HF_HOME": "/cache/hf",
        "HF_HUB_CACHE": "/cache/hf/hub",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
    })
    .uv_pip_install(
        "torch==2.5.1", "torchvision==0.20.1",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install_from_requirements("requirements.txt")
    # dust3r/croco are vendored in src/, but pull their transitive deps here.
    .uv_pip_install("einops", "roma", "trimesh", "huggingface_hub")
    .add_local_dir(
        "./src", remote_path="/root/ri3d/src",
        ignore=["__pycache__", "*.pyc", "*.pt"],
    )
)

SRC_PATH = "/root/ri3d/src"


def _cfg_for(scene: str | None, n_views: str = "3"):
    """Build an RI3DConfig pinned to the volume mount points."""
    import sys
    if SRC_PATH not in sys.path:
        sys.path.insert(0, SRC_PATH)
    from config import RI3DConfig
    return RI3DConfig(
        scene_dir=Path(f"/dataset/{scene}") if scene else None,
        dataset_dir=Path("/dataset"),
        output_dir=Path("/output"),
        n_views=n_views,
    )


def _common_setup():
    import sys
    if SRC_PATH not in sys.path:
        sys.path.insert(0, SRC_PATH)
    from utils import enable_fast_math
    enable_fast_math(verbose=True)


# ─── Per-scene stage functions ────────────────────────────────────────────────
# Each is a plain @app.function so .map() fans them out over scenes — one
# L40S per scene, fully parallel. They reuse the existing per-scene helpers
# from run_pipeline.py / step modules unchanged.

@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOURS)
def prep_scene(scene: str, n_views: str = "3"):
    _common_setup()
    cfg = _cfg_for(scene, n_views)
    from run_pipeline import run_prep_scene
    run_prep_scene(cfg)
    output_vol.commit()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOURS)
def train_loo_scene(scene: str):
    _common_setup()
    cfg = _cfg_for(scene)
    from step5_repair_model import generate_leave_one_out_data
    generate_leave_one_out_data(cfg)
    output_vol.commit()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOURS)
def train_repair_scene(scene: str):
    _common_setup()
    cfg = _cfg_for(scene)
    from step5_repair_model import train_repair_model, test_repair_model
    train_repair_model(cfg)
    test_repair_model(cfg)
    output_vol.commit()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOURS)
def train_inpaint_scene(scene: str):
    _common_setup()
    cfg = _cfg_for(scene)
    from step7_inpainting_model import train_inpainting_model, test_inpainting_model
    train_inpainting_model(cfg)
    test_inpainting_model(cfg)
    output_vol.commit()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=4 * HOURS)
def optimize_scene(scene: str):
    _common_setup()
    cfg = _cfg_for(scene)
    from run_pipeline import run_optimize_scene
    run_optimize_scene(cfg)
    output_vol.commit()


# ─── Bootstrap helpers ────────────────────────────────────────────────────────

@app.function(image=image, volumes={"/cache/hf": hf_vol}, timeout=30 * 60)
def _download_models():
    """Pre-fetch every HF model the pipeline uses into the cache volume so
    the first real run skips ~10 GB of downloads on a paid GPU."""
    import os
    os.environ["HF_HOME"] = "/cache/hf"
    from huggingface_hub import snapshot_download

    repos = [
        ("stable-diffusion-v1-5/stable-diffusion-v1-5",
         ["*.ckpt", "*.bin", "*.onnx*", "*.msgpack", "*.non_ema*"]),
        ("lllyasviel/control_v11f1e_sd15_tile", ["*.ckpt", "*.bin"]),
        ("runwayml/stable-diffusion-inpainting",
         ["*.ckpt", "*.bin", "*.onnx*", "*.msgpack", "*.non_ema*"]),
        ("depth-anything/Depth-Anything-V2-Small-hf", []),
        ("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt", []),
    ]
    for repo, ignore in repos:
        print(f"→ {repo}")
        snapshot_download(repo, ignore_patterns=ignore or None)
    hf_vol.commit()
    print("done.")


@app.function(image=image, volumes={"/dataset": dataset_vol})
def _list_scenes() -> list[str]:
    """Return scene subdirectories that actually contain images."""
    import os
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    out = []
    for name in sorted(os.listdir("/dataset")):
        d = f"/dataset/{name}"
        if not os.path.isdir(d):
            continue
        try:
            files = os.listdir(d)
        except OSError:
            continue
        if any(os.path.splitext(f)[1].lower() in exts for f in files):
            out.append(name)
    return out


# ─── Local orchestration ──────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    scene: str = "",
    n_views: str = "3",
    prep: bool = False,
    train_loo: bool = False,
    train_repair: bool = False,
    train_inpaint: bool = False,
    train: bool = False,
    optimize: bool = False,
    seed_models: bool = False,
    seed_dataset: bool = False,
):
    """Entry point — composes prep → loo → repair → inpaint → optimize.

    --train is shorthand for --train-loo --train-repair --train-inpaint, just
    like run_pipeline.py. Without --scene, every requested stage fans out
    over all scenes on the dataset volume.
    """
    if seed_dataset:
        _seed_dataset_local()

    if seed_models:
        print("Pre-downloading HF models into ri3d-hf-cache volume...")
        _download_models.remote()

    do_loo = train_loo or train
    do_repair = train_repair or train
    do_inpaint = train_inpaint or train
    do_anything = prep or do_loo or do_repair or do_inpaint or optimize

    if not do_anything:
        if not (seed_models or seed_dataset):
            raise SystemExit(
                "nothing to do — pass --prep / --train[-loo|-repair|-inpaint] / "
                "--optimize, or a --seed-* helper"
            )
        return

    if optimize and not scene:
        raise SystemExit("--optimize requires --scene <name>")

    scenes = [scene] if scene else _list_scenes.remote()
    if not scenes:
        raise SystemExit(
            "no scenes on the dataset volume — run with --seed-dataset, or "
            "`modal volume put ri3d-dataset ./dataset/<scene> /<scene>`"
        )
    print(f"Scenes: {scenes}")

    if prep:
        print(f"\n=== prep ({len(scenes)} scenes) ===")
        list(prep_scene.starmap([(s, n_views) for s in scenes]))

    if do_loo:
        print(f"\n=== train_loo ({len(scenes)} scenes) ===")
        list(train_loo_scene.map(scenes))

    if do_repair:
        print(f"\n=== train_repair ({len(scenes)} scenes) ===")
        list(train_repair_scene.map(scenes))

    if do_inpaint:
        print(f"\n=== train_inpaint ({len(scenes)} scenes) ===")
        list(train_inpaint_scene.map(scenes))

    if optimize:
        print(f"\n=== optimize ({scene}) ===")
        optimize_scene.remote(scene)

    print("\nAll requested stages complete.")
    print("Pull artifacts:  modal volume get ri3d-output <scene> ./output/")


def _seed_dataset_local():
    """Sync local ./dataset/ into the ri3d-dataset volume.

    Runs in the local entrypoint process — uses Modal's batch_upload API
    directly (no GPU container needed).
    """
    local_dataset = Path("./dataset").resolve()
    if not local_dataset.is_dir():
        raise SystemExit(f"./dataset not found at {local_dataset}")

    scene_dirs = [
        p for p in sorted(local_dataset.iterdir())
        if p.is_dir() and any(
            f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
            for f in p.iterdir()
        )
    ]
    if not scene_dirs:
        raise SystemExit(f"no scene subdirs with images found in {local_dataset}")

    print(f"Uploading {len(scene_dirs)} scenes → ri3d-dataset volume:")
    with dataset_vol.batch_upload(force=True) as batch:
        for d in scene_dirs:
            print(f"  {d.name}")
            batch.put_directory(str(d), f"/{d.name}")
    print("done.")
