"""RI3D Full Pipeline Runner.

Workflow:
  1. Stage flags compose. Order is fixed: prep → loo → repair → inpaint.
       --prep           Steps 1-4 (DUSt3R, depth, fusion, init)
       --train_loo      LOO image-pair generation (step 5 data)
       --train_repair   Repair ControlNet fine-tune (step 5 train; needs LOO pairs)
       --train_inpaint  Inpainting UNet fine-tune (step 7)
       --train          shorthand for all three train stages
     Across multiple scenes, each stage runs scene-by-scene with the heavy
     models loaded once per stage (no per-scene reloads).
       python run_pipeline.py --prep                              # all scenes
       python run_pipeline.py --prep --train                      # full prep + train, all scenes
       python run_pipeline.py --train_repair --scene X            # one scene, repair only
       python run_pipeline.py --train_loo --train_inpaint         # all scenes, two stages

  2. Optimize a specific scene (steps 6+8):
       python run_pipeline.py --scene dataset/garden --optimize

  OR run everything for a single scene (uses all scenes for model training):
       python run_pipeline.py --scene dataset/garden

  OR run only a specific step:
       python run_pipeline.py --scene dataset/garden --step 3 --only
"""
import argparse
from pathlib import Path

from config import RI3DConfig


def _build_scene_cfgs(cfg: RI3DConfig) -> list[RI3DConfig]:
    """Build per-scene configs for all scenes in the dataset."""
    scenes = cfg.list_scenes()
    return [
        RI3DConfig(
            scene_dir=scene_dir, dataset_dir=cfg.dataset_dir,
            output_dir=cfg.output_dir, n_views=cfg.n_views,
            device=cfg.device, dtype=cfg.dtype,
        )
        for scene_dir in scenes
    ]


def run_prep_scene(cfg: RI3DConfig):
    """Run steps 1-4 for a single scene."""
    from step1_dust3r import run_dust3r
    from step2_mono_depth import run_mono_depth
    from step3_depth_fusion import run_depth_fusion
    from step4_gaussian_init import run_step4

    print(f"\n{'='*60}")
    print(f"  Preparing scene: {cfg.scene_name}")
    print(f"{'='*60}\n")

    print("--- Step 1: DUSt3R ---")
    run_dust3r(cfg)

    print("\n--- Step 2: Monocular Depth ---")
    run_mono_depth(cfg)

    print("\n--- Step 3: Depth Fusion ---")
    run_depth_fusion(cfg)

    print("\n--- Step 4: Gaussian Init ---")
    run_step4(cfg)


def run_prep_all_scenes(cfg: RI3DConfig):
    """Run steps 1-4 for ALL scenes, batched by step to avoid model reload.

    Instead of processing each scene through all 4 steps before moving on,
    we load each heavy model once and run it across all scenes:
      1. Load DUSt3R → run step 1 for all scenes → unload
      2. Load DepthAnything → run step 2 for all scenes → unload
      3. Run step 3 for all scenes (CPU, no model)
      4. Run step 4 for all scenes (gsplat, lightweight)
    """
    import torch
    from step1_dust3r import run_dust3r
    from step2_mono_depth import run_mono_depth
    from step3_depth_fusion import run_depth_fusion
    from step4_gaussian_init import run_step4

    scene_cfgs = _build_scene_cfgs(cfg)
    print(f"Preparing {len(scene_cfgs)} scenes (batched by step)...")

    # Track which scenes are fully done (already have init_gaussians.pt)
    done = set()
    for sc in scene_cfgs:
        if (sc.scene_output_dir() / "init_gaussians.pt").exists():
            done.add(sc.scene_name)
            print(f"  Skipping {sc.scene_name}: already prepared")
    remaining = [sc for sc in scene_cfgs if sc.scene_name not in done]
    if not remaining:
        print("All scenes already prepared.")
        return

    # --- Step 1: DUSt3R ---
    need_step1 = [sc for sc in remaining
                  if not (sc.scene_output_dir() / "dust3r_poses.pt").exists()]
    if need_step1:
        print(f"\n{'='*60}")
        print(f"  Step 1: DUSt3R — {len(need_step1)} scenes")
        print(f"{'='*60}")
        from dust3r.model import AsymmetricCroCo3DStereo
        model = AsymmetricCroCo3DStereo.from_pretrained(cfg.dust3r_model).to(cfg.device)
        for sc in need_step1:
            print(f"\n--- {sc.scene_name} ---")
            run_dust3r(sc, model=model)
        del model
        torch.cuda.empty_cache()
    else:
        print("Step 1: all scenes already done.")

    # --- Step 2: Monocular Depth (load pipeline once) ---
    need_step2 = [sc for sc in remaining
                  if not (sc.scene_output_dir() / "mono_depths").exists()
                  or not any((sc.scene_output_dir() / "mono_depths").iterdir())]
    if need_step2:
        print(f"\n{'='*60}")
        print(f"  Step 2: Monocular Depth — {len(need_step2)} scenes")
        print(f"{'='*60}")
        from transformers import pipeline as hf_pipeline
        depth_pipe = hf_pipeline(
            "depth-estimation",
            model=cfg.depth_model,
            device=cfg.device,
            torch_dtype=cfg.dtype,
        )
        for sc in need_step2:
            print(f"\n--- {sc.scene_name} ---")
            run_mono_depth(sc, depth_pipe=depth_pipe)
        del depth_pipe
        torch.cuda.empty_cache()
    else:
        print("Step 2: all scenes already done.")

    # --- Step 3: Depth Fusion (CPU, no heavy model) ---
    need_step3 = [sc for sc in remaining
                  if not (sc.scene_output_dir() / "fused_depths").exists()
                  or not any((sc.scene_output_dir() / "fused_depths").iterdir())]
    if need_step3:
        print(f"\n{'='*60}")
        print(f"  Step 3: Depth Fusion — {len(need_step3)} scenes")
        print(f"{'='*60}")
        for sc in need_step3:
            print(f"\n--- {sc.scene_name} ---")
            run_depth_fusion(sc)
    else:
        print("Step 3: all scenes already done.")

    # --- Step 4: Gaussian Init (gsplat rendering) ---
    need_step4 = [sc for sc in remaining
                  if not (sc.scene_output_dir() / "init_gaussians.pt").exists()]
    if need_step4:
        print(f"\n{'='*60}")
        print(f"  Step 4: Gaussian Init — {len(need_step4)} scenes")
        print(f"{'='*60}")
        for sc in need_step4:
            print(f"\n--- {sc.scene_name} ---")
            run_step4(sc)
    else:
        print("Step 4: all scenes already done.")


def run_stages(cfg: RI3DConfig, *, do_prep: bool = False, do_loo: bool = False,
               do_repair: bool = False, do_inpaint: bool = False,
               single_scene: bool = False):
    """Run requested pipeline stages in dependency order.

    Stages: prep (1-4) → loo → repair → inpaint. Across multiple scenes,
    each stage iterates scene-by-scene with the heavy components loaded
    once per stage — no per-scene model reloads.

    Stages that haven't been requested are simply skipped; whatever is on
    disk for the unrequested stages stays untouched. Stages that ARE
    requested always run for every applicable scene (no auto-skip / no
    staleness detection — invoke explicitly).
    """
    import torch

    # --- Prep (steps 1-4): builds the inputs train stages need ---
    if do_prep:
        if single_scene:
            run_prep_scene(cfg)
        else:
            run_prep_all_scenes(cfg)

    if not (do_loo or do_repair or do_inpaint):
        return

    if single_scene:
        scene_cfgs = [cfg]
    else:
        scene_cfgs = _build_scene_cfgs(cfg)
    ready = [sc for sc in scene_cfgs
             if (sc.scene_output_dir() / "init_gaussians.pt").exists()]
    if not ready:
        print("No prepared scenes found. Run --prep first.")
        return

    requested = [n for n, on in (("loo", do_loo), ("repair", do_repair),
                                  ("inpaint", do_inpaint)) if on]
    print(f"\n{'='*60}")
    print(f"  Training [{', '.join(requested)}] over {len(ready)} scene(s)")
    print(f"{'='*60}")

    # --- LOO data generation (no diffusion components — gsplat only) ---
    if do_loo:
        from step5_repair_model import generate_leave_one_out_data
        print(f"\n--- LOO data — {len(ready)} scenes ---")
        for sc in ready:
            print(f"\n--- {sc.scene_name} ---")
            generate_leave_one_out_data(sc)

    # --- Repair model: full ControlNet fine-tune ---
    # Share frozen SD 1.5 (VAE + UNet) and the rare-token text embedding
    # across scenes — they don't vary per scene and reloading wastes ~50 MB
    # + multiple seconds each.
    if do_repair:
        from step5_repair_model import train_repair_model, test_repair_model
        from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
        from transformers import CLIPTextModel, CLIPTokenizer

        print(f"\n--- Repair Model — {len(ready)} scenes ---")
        dtype = cfg.dtype
        device = cfg.device
        print("Loading shared SD 1.5 components (frozen)...")
        tokenizer = CLIPTokenizer.from_pretrained(cfg.sd_model, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(
            cfg.sd_model, subfolder="text_encoder", torch_dtype=dtype).to(device)
        vae = AutoencoderKL.from_pretrained(
            cfg.sd_model, subfolder="vae", torch_dtype=dtype).to(device)
        unet = UNet2DConditionModel.from_pretrained(
            cfg.sd_model, subfolder="unet", torch_dtype=dtype).to(device)
        noise_scheduler = DDPMScheduler.from_pretrained(cfg.sd_model, subfolder="scheduler")
        text_encoder.requires_grad_(False)
        vae.requires_grad_(False)
        unet.requires_grad_(False)
        with torch.no_grad():
            tokens = tokenizer(cfg.repair_positive_prompt, padding="max_length",
                               max_length=77, truncation=True,
                               return_tensors="pt").input_ids.to(device)
            text_embeds = text_encoder(tokens)[0]
        del text_encoder, tokenizer
        torch.cuda.empty_cache()

        repair_components = {
            "vae": vae, "unet": unet,
            "text_embeds": text_embeds, "noise_scheduler": noise_scheduler,
        }
        for sc in ready:
            print(f"\n--- {sc.scene_name} ---")
            train_repair_model(sc, shared_components=repair_components)
            test_repair_model(sc)

        del vae, unet, text_embeds, repair_components
        torch.cuda.empty_cache()

    # --- Inpainting model: full UNet fine-tune (RealFill-style) ---
    if do_inpaint:
        from step7_inpainting_model import train_inpainting_model, test_inpainting_model
        from diffusers import AutoencoderKL, DDPMScheduler
        from transformers import CLIPTextModel, CLIPTokenizer

        print(f"\n--- Inpainting Model — {len(ready)} scenes ---")
        dtype = cfg.dtype
        device = cfg.device
        inpaint_model_id = "runwayml/stable-diffusion-inpainting"
        print("Loading shared SD inpainting components (frozen)...")
        tokenizer = CLIPTokenizer.from_pretrained(inpaint_model_id, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(
            inpaint_model_id, subfolder="text_encoder", torch_dtype=dtype).to(device)
        vae = AutoencoderKL.from_pretrained(
            inpaint_model_id, subfolder="vae", torch_dtype=dtype).to(device)
        noise_scheduler = DDPMScheduler.from_pretrained(inpaint_model_id, subfolder="scheduler")
        text_encoder.requires_grad_(False)
        vae.requires_grad_(False)
        with torch.no_grad():
            tokens = tokenizer("", padding="max_length", max_length=77,
                               return_tensors="pt").input_ids.to(device)
            text_embeds = text_encoder(tokens)[0]

        inpaint_components = {
            "vae": vae, "text_embeds": text_embeds,
            "noise_scheduler": noise_scheduler,
        }
        for sc in ready:
            print(f"\n--- {sc.scene_name} ---")
            train_inpainting_model(sc, shared_components=inpaint_components)
            test_inpainting_model(sc)

        del text_encoder, vae, text_embeds, inpaint_components
        torch.cuda.empty_cache()


def run_optimize_scene(cfg: RI3DConfig):
    """Run steps 6+8 (optimization) for a single scene."""
    from step6_stage1_optim import run_stage1
    from step8_stage2_optim import run_stage2

    print(f"\n{'='*60}")
    print(f"  Optimizing scene: {cfg.scene_name}")
    print(f"{'='*60}\n")

    print("--- Step 6: Stage 1 ---")
    run_stage1(cfg)

    print("\n--- Step 8: Stage 2 ---")
    run_stage2(cfg)


def run_single_step(step_num: int, cfg: RI3DConfig):
    """Run a single pipeline step."""
    STEPS = {
        1: ("DUSt3R: camera poses + coarse depth", "step1_dust3r", "run_dust3r"),
        2: ("Depth Anything V2: monocular depth", "step2_mono_depth", "run_mono_depth"),
        3: ("Poisson depth fusion", "step3_depth_fusion", "run_depth_fusion"),
        4: ("Gaussian initialization + render", "step4_gaussian_init", "run_step4"),
        5: ("Repair model training (all scenes)", "step5_repair_model", "run_step5"),
        6: ("Stage 1 optimization", "step6_stage1_optim", "run_stage1"),
        7: ("Inpainting model training (all scenes)", "step7_inpainting_model", "run_step7"),
        8: ("Stage 2 optimization", "step8_stage2_optim", "run_stage2"),
    }

    name, module_name, func_name = STEPS[step_num]
    print(f"\n{'='*60}")
    print(f"  Step {step_num}: {name}")
    print(f"{'='*60}\n")

    module = __import__(module_name)
    func = getattr(module, func_name)
    func(cfg)


def main():
    import torch
    # cuDNN benchmark: pick fastest conv algos per input shape. Steps 5 & 7
    # used to set this themselves; lift to one place so it's always on for
    # any entry path (single-step, --train, full pipeline).
    torch.backends.cudnn.benchmark = True

    parser = argparse.ArgumentParser(description="RI3D Pipeline")
    parser.add_argument("--scene", type=str, default=None, help="Path to a single scene directory")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset root (all scenes)")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--n_views", type=str, default="3",
                        help="Number of views (int), or comma-separated filenames "
                             "e.g. 'DSC_001.jpg,DSC_005.jpg' (only with --scene). "
                             "For multi-scene prep, use views.txt in each scene dir.")

    # Mode flags
    parser.add_argument("--prep", action="store_true", help="Run steps 1-4 for all scenes")
    parser.add_argument("--train", action="store_true",
                        help="Run all three training stages (LOO data + repair + inpaint)")
    parser.add_argument("--train_loo", action="store_true",
                        help="Generate leave-one-out training pairs (step 5 data)")
    parser.add_argument("--train_repair", action="store_true",
                        help="Train per-scene repair ControlNet (step 5; needs LOO pairs)")
    parser.add_argument("--train_inpaint", action="store_true",
                        help="Train per-scene inpainting UNet (step 7)")
    parser.add_argument("--optimize", action="store_true", help="Run optimization (steps 6+8) for --scene")
    parser.add_argument("--test_repair", action="store_true", help="Test repair model only (no training)")

    # Single step mode
    parser.add_argument("--step", type=int, default=None, help="Run a specific step (1-8)")
    parser.add_argument("--only", action="store_true", help="Run only the specified --step")

    args = parser.parse_args()

    # --train is shorthand for all three train sub-stages. --prep composes
    # with them: e.g. --prep --train_loo runs prep → loo for every scene.
    do_prep = args.prep
    do_loo = args.train_loo or args.train
    do_repair = args.train_repair or args.train
    do_inpaint = args.train_inpaint or args.train
    stages_requested = do_prep or do_loo or do_repair or do_inpaint

    # Validate: comma-separated filenames only with --scene
    is_filename_list = not args.n_views.isdigit()
    if is_filename_list and args.scene is None:
        parser.error("--n_views with filenames requires --scene. "
                     "For multi-scene prep, use views.txt in each scene dir.")

    # Build config — pass None for unset paths so RI3DConfig defaults apply
    scene_dir = Path(args.scene) if args.scene else None
    dataset_dir = Path(args.dataset) if args.dataset else None
    output_dir = Path(args.output) if args.output else None

    # If scene is given but dataset is not, infer dataset from scene's parent
    if scene_dir is not None and dataset_dir is None:
        dataset_dir = scene_dir.parent

    cfg = RI3DConfig(
        scene_dir=scene_dir,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        n_views=args.n_views,
    )

    print(f"RI3D Pipeline")
    print(f"  Scene: {args.scene or '(all scenes)'}")
    print(f"  Dataset: {cfg.dataset_dir}")
    print(f"  N views: {cfg.n_views}")
    print(f"  Output: {cfg.output_dir}")
    print(f"  Device: {cfg.device}, dtype: {cfg.dtype}")

    # Test repair model only
    if args.test_repair:
        if args.scene is None:
            parser.error("--scene is required for --test_repair")
        from step5_repair_model import test_repair_model
        test_repair_model(cfg)
        return

    # Single step mode
    if args.step is not None:
        if args.scene is None and args.step not in (5, 7):
            parser.error("--scene is required for this step")
        run_single_step(args.step, cfg)
        return

    # Stage mode: any combination of --prep / --train_loo / --train_repair /
    # --train_inpaint (or --train as shorthand for all three train stages)
    if stages_requested:
        run_stages(cfg, do_prep=do_prep, do_loo=do_loo, do_repair=do_repair,
                   do_inpaint=do_inpaint, single_scene=args.scene is not None)
        return

    # Optimize mode: steps 6+8 for one scene
    if args.optimize:
        if args.scene is None:
            parser.error("--scene is required for --optimize")
        run_optimize_scene(cfg)
        return

    # Default: full pipeline for one scene (using all scenes for model training)
    if args.scene is None:
        parser.error("Provide --scene, or use --prep / --train[_loo|_repair|_inpaint] / --optimize")

    # Full pipeline: prep + train across all scenes, then optimize the named scene
    run_stages(cfg, do_prep=True, do_loo=True, do_repair=True, do_inpaint=True)
    run_optimize_scene(cfg)

    ckpt = cfg.scene_output_dir() / "checkpoints" / "final_checkpoint.pt"
    print(f"\n{'='*60}")
    print(f"  Pipeline complete!")
    print(f"  Checkpoint: {ckpt}")
    print(f"  Renders: {cfg.scene_output_dir() / 'stage2_renders'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
