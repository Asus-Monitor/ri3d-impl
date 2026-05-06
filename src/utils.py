"""Shared utilities used across multiple pipeline steps.

Consolidates code that was duplicated across step files:
  - save_depth_vis: depth map visualization (was in step1, step2, step3)
  - prepare_for_pipeline: image resize for diffusion (was in step5)
  - estimate_mono_depth / clear_mono_depth_cache: monocular depth (was in step8)
  - load_gt_images: GT image loading at render resolution (was in step5, step6, step8)
  - load_mono_depths: mono depth loading with convention fix (was in step6, step8)
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RI3DConfig


def enable_fast_math(verbose: bool = False) -> None:
    """One-shot CUDA perf toggles. Idempotent — safe to call from every entry path.

    - cuDNN benchmark: pick the fastest conv kernel per input shape (was already
      set in run_pipeline.main; lifted here so single-step / Modal entries get it
      too).
    - TF32 on matmul + cuDNN: ~2× free on Ampere/Ada/Hopper/Blackwell tensor
      cores at <1e-3 numerical drift — fine for our inference and optimization.
    - float32 matmul precision "high": same TF32 path via the newer API.
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    if verbose and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[fast-math] {name} ({gb:.1f} GiB), TF32 on, cuDNN benchmark on")


def archive_dir(path: Path) -> Path | None:
    """If `path` exists, rename it to `path.N` for the next free N. Returns the new path."""
    path = Path(path)
    if not path.exists():
        return None
    n = 1
    while True:
        candidate = path.with_name(f"{path.name}.{n}")
        if not candidate.exists():
            path.rename(candidate)
            return candidate
        n += 1


def save_depth_vis(depth: np.ndarray, path: Path, title: str = ""):
    """Save a depth map as a colorized PNG.

    Handles zero/invalid depths by computing percentiles only on valid pixels.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    valid = depth[depth > 0]
    if len(valid) > 0:
        vmin, vmax = np.percentile(valid, [2, 98])
    else:
        vmin, vmax = depth.min(), depth.max()
    im = ax.imshow(depth, cmap="turbo", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _diffusion_target_size(H: int, W: int, target_short_side: int = 512) -> tuple[int, int]:
    """Compute (pipe_h, pipe_w) for a (H, W) image, multiples of 8."""
    if H <= W:
        pipe_h = target_short_side
        pipe_w = int(W * target_short_side / H)
    else:
        pipe_w = target_short_side
        pipe_h = int(H * target_short_side / W)
    return (pipe_h // 8) * 8, (pipe_w // 8) * 8


def prepare_for_pipeline(image: Image.Image, target_short_side: int = 512) -> tuple[Image.Image, int, int]:
    """Resize a PIL image preserving aspect ratio for diffusion pipeline input.

    Per paper (Sec 4.2): "resize the input images during fine-tuning so that
    their smallest dimension (typically height) is 512 pixels". Dims are
    rounded to multiples of 8 for VAE latent alignment.

    Returns (resized_pil, pipe_h, pipe_w).
    """
    W_orig, H_orig = image.size
    pipe_h, pipe_w = _diffusion_target_size(H_orig, W_orig, target_short_side)
    if (H_orig, W_orig) == (pipe_h, pipe_w):
        return image, pipe_h, pipe_w
    return image.resize((pipe_w, pipe_h), Image.LANCZOS), pipe_h, pipe_w


def estimate_mono_depth(image_tensor: torch.Tensor, cfg: RI3DConfig) -> torch.Tensor:
    """Run monocular depth estimation on an image tensor.

    Returns proper depth (larger = farther). Depth Anything V2 outputs inverse
    depth (disparity), so we invert it here to match rendered depth convention.

    Uses a cached pipeline to avoid reloading the model on every call.

    Args:
        image_tensor: (H, W, 3) float tensor in [0, 1]
    Returns:
        depth: (H, W) float tensor, proper depth (larger = farther)
    """
    from transformers import pipeline as hf_pipeline

    H, W = image_tensor.shape[:2]
    img_np = (image_tensor.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    img_pil = Image.fromarray(img_np)

    if not hasattr(estimate_mono_depth, "_pipe"):
        estimate_mono_depth._pipe = hf_pipeline(
            "depth-estimation", model=cfg.depth_model,
            device=cfg.device, torch_dtype=cfg.dtype,
        )
    with torch.no_grad():
        result = estimate_mono_depth._pipe(img_pil)

    mono = result["predicted_depth"]
    if mono.dim() == 3:
        mono = mono.squeeze(0)
    mono = F.interpolate(
        mono.unsqueeze(0).unsqueeze(0).float(),
        size=(H, W), mode="bilinear", align_corners=False,
    ).squeeze()

    # Depth Anything V2 outputs inverse depth (closer = larger).
    # Convert to proper depth (closer = smaller).
    mono = 1.0 / (mono + 1e-6)

    return mono.to(image_tensor.device)


def clear_mono_depth_cache():
    """Free the cached Depth Anything pipeline from GPU."""
    if hasattr(estimate_mono_depth, "_pipe"):
        del estimate_mono_depth._pipe
        torch.cuda.empty_cache()


def load_gt_images(image_paths: list[str], H: int, W: int,
                   device: str = "cuda") -> list[torch.Tensor]:
    """Load GT images resized to (H, W) as float tensors on device."""
    gt_images = []
    for ip in image_paths:
        img = Image.open(ip).convert("RGB").resize((W, H), Image.LANCZOS)
        gt_images.append(torch.from_numpy(np.array(img)).float().to(device) / 255.0)
    return gt_images


def load_mono_depths(out_dir: Path, n_images: int,
                     device: str = "cuda") -> list[torch.Tensor]:
    """Load mono depths and convert to proper depth (larger = farther).

    Step 2 saves Depth Anything V2 output as-is (inverse depth / disparity);
    invert here so callers see the same convention as rendered/DUSt3R depth.
    """
    mono_depths = []
    for i in range(n_images):
        md = torch.load(out_dir / "mono_depths" / f"mono_depth_{i:03d}.pt",
                         weights_only=True).float()
        md = 1.0 / (md + 1e-6)
        mono_depths.append(md.to(device))
    return mono_depths


def compute_camera_weights(novel_c2w: torch.Tensor,
                            input_c2w: torch.Tensor) -> torch.Tensor:
    """λ_j weights for M novel cams against N input cams: closer → higher weight.

    Vectorized over all novel cameras at once.

    Args:
        novel_c2w: (M, 4, 4)
        input_c2w: (N, 4, 4)
    Returns:
        weights: (M,) in [0.1, 1.0]
    """
    novel_pos = novel_c2w[:, :3, 3]            # (M, 3)
    input_pos = input_c2w[:, :3, 3]            # (N, 3)
    # Pairwise distances (M, N)
    dists = (input_pos.unsqueeze(0) - novel_pos.unsqueeze(1)).norm(dim=-1)
    min_dist = dists.min(dim=1).values         # (M,)
    mean_dist = dists.mean(dim=1)              # (M,)
    weights = torch.exp(-min_dist / (mean_dist + 1e-8))
    return weights.clamp(0.1, 1.0)


def compute_render_hw(depth_shape: tuple, short_side: int) -> tuple[int, int]:
    """Render (H, W) at `short_side`, preserving depth aspect, mults of 8."""
    H_d, W_d = depth_shape
    if H_d <= W_d:
        H, W = short_side, round(W_d * short_side / H_d)
    else:
        W, H = short_side, round(H_d * short_side / W_d)
    return (H // 8) * 8, (W // 8) * 8


def scale_intrinsics(K: torch.Tensor, H_old: int, W_old: int,
                      H_new: int, W_new: int) -> torch.Tensor:
    """Scale (..., 3, 3) intrinsics from one image plane to another."""
    K = K.clone()
    sx, sy = W_new / W_old, H_new / H_old
    K[..., 0, 0] *= sx
    K[..., 1, 1] *= sy
    K[..., 0, 2] *= sx
    K[..., 1, 2] *= sy
    return K


def _resize_depth(d: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Bilinear resize a (H_old, W_old) depth tensor to (H, W)."""
    return F.interpolate(
        d.float().unsqueeze(0).unsqueeze(0), size=(H, W),
        mode="bilinear", align_corners=False,
    ).squeeze()


def refresh_repaired_views(
    *,
    repair_pipe,
    repair_image_fn,
    src_images: list[torch.Tensor],
    cur_strength: float,
    cfg: RI3DConfig,
    compute_bg_mask: bool = True,
):
    """Run the repair pipeline + (optional) bg-mask computation across N views.

    Centralizes the per-view loop body that step6 (stage 1) and step8 (stage 2)
    both ran inline. Each src image is repaired in turn; if compute_bg_mask is
    on, mono-depth is estimated on the repaired image and Otsu's threshold
    yields the cached background mask used for opacity/inpaint regularization.

    Args:
        repair_pipe: a loaded ControlNet img2img pipeline (already on device).
        repair_image_fn: callable(pipe, img, cfg, *, strength_override) -> tensor.
            Passed in to avoid an import cycle (step6 owns repair_image).
        src_images: list of (H, W, 3) GPU tensors in [0,1] — the input to repair
            for each view (e.g. plain render in stage 1; render-or-inpainted in
            stage 2).
        cur_strength: the per-refresh DDIM denoise strength (already adapted).
        compute_bg_mask: skip when the caller already has bg masks from another
            source (e.g. stage 2 computes bg from rendered depth pre-inpaint).
    Returns:
        repaired_views: list of (H, W, 3) clamped repaired tensors.
        bg_masks: list of (H, W) float tensors, or list of Nones if disabled.
    """
    from gaussian_trainer import compute_background_mask

    repaired_views: list[torch.Tensor] = []
    bg_masks: list[torch.Tensor | None] = []

    for src in src_images:
        repaired = repair_image_fn(
            repair_pipe, src, cfg, strength_override=cur_strength,
        ).clamp(0, 1)
        repaired_views.append(repaired)

        if compute_bg_mask:
            mono_d = estimate_mono_depth(repaired, cfg)
            bg_masks.append(
                compute_background_mask(mono_d, cfg.bg_mask_n_clusters).to(repaired.device)
            )
        else:
            bg_masks.append(None)

    return repaired_views, bg_masks


def load_scene_data(cfg: RI3DConfig):
    """Load the per-scene tensors shared by stage1/stage2 optimization.

    Render res is derived from cfg.render_short_side (not depth res). Depths
    are upsampled and intrinsics scaled to match. DUSt3R/init stay at native
    depth res — only rasterization, GT loading, and depth supervision use the
    target render res.

    Returns dict with: image_paths, poses, intrinsics, n_images, H, W,
    gt_images, mono_depths, out_dir.
    """
    out_dir = cfg.scene_output_dir()
    device = cfg.device

    image_paths = cfg.load_image_paths()
    poses = torch.load(out_dir / "dust3r_poses.pt", weights_only=True).float().to(device)
    K_native = torch.load(out_dir / "dust3r_intrinsics.pt", weights_only=True).float()
    n_images = len(image_paths)

    fused_depth_0 = torch.load(out_dir / "fused_depths" / "fused_depth_000.pt", weights_only=True)
    H_native, W_native = fused_depth_0.shape
    H, W = compute_render_hw((H_native, W_native), cfg.render_short_side)
    intrinsics = scale_intrinsics(K_native, H_native, W_native, H, W).to(device)

    gt_images = load_gt_images(image_paths, H, W, device)
    mono_native = load_mono_depths(out_dir, n_images, device)
    mono_depths = [_resize_depth(d, H, W) for d in mono_native]

    return {
        "out_dir": out_dir,
        "image_paths": image_paths,
        "poses": poses,
        "intrinsics": intrinsics,
        "n_images": n_images,
        "H": H,
        "W": W,
        "gt_images": gt_images,
        "mono_depths": mono_depths,
    }
