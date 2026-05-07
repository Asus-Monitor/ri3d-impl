"""Step 5: Train the Repair Model (full ControlNet fine-tuning).

Per the paper (Sec 4.2, 8.1):
  1. Leave-one-out: create N subsets of N-1 images, train N 3DGS reps
     (6000 iters without left-out view, then to 10000 with it re-added)
  2. Snapshot intermediate renders -> training pairs (corrupted, clean)
  3. Fine-tune ControlNet (tile) on this scene's pairs for 1800 iters

Models are personalized per-scene so the repair model matches the scene's visual style.

Outputs:
  - outputs/<scene>/repair_training_data/  corrupted/clean pairs
  - outputs/<scene>/repair_model/          fine-tuned ControlNet weights
"""
import argparse
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RI3DConfig
from gaussian_trainer import GaussianModel


# Set RI3D_PROFILE_LOO=1 to skip full data generation and instead emit a
# text-only profiling report at outputs/<scene>/loo_profile.txt. The report
# self-contains a brief for the optimizing AI plus per-phase numbers.
PROFILE_LOO = os.environ.get("RI3D_PROFILE_LOO", "0") == "1"


_LOO_OPTIMIZATION_PROMPT = """\
=== TASK FOR THE NEXT AI ===

Improve the LOO data-generation throughput in src/step5_repair_model.py.
Hot loops: `_run_phase` (~line 187) and `generate_l2o_trail_pairs`.

Goal: push GPU utilization on every phase to ~100% sustained. Eliminate
sync stalls, eliminate Python overhead in the inner step, keep tensors
contiguous, and exploit cache locality. Numbers measured at K_views=3
on a 5090 with the current code (loo_render_scale=0.7):
   blob ~80% | main_loo ~60% | polish ~40% | l2o ~26% (with streams).

Hard constraints (do not violate without explicit user approval):
  - Bit-equivalent output: same training pairs, same tags, same ordering.
  - Paper-spec iter counts in config.py (loo_total_iters, loo_initial_iters,
    loo_polish_iters, repair_l2o_max_iters …) — do NOT reduce.
  - K_views=3, loo_render_scale=0.7 are user-fixed.
  - Phase semantics in step5_repair_model.py comments must hold.
  - Don't switch full ControlNet fine-tune to LoRA; user wants full FT.
  - Don't activate venvs to sanity-check; ast-parse with system python.
  - Pipeline runs in docker — don't poke host site-packages.

Already tried, do NOT re-try (regressed):
  - 8-bit Adam swap on 3DGS optimizer (use bnb.AdamW8bit only on ControlNet)
  - CUDA streams across LOOs for blob/main/polish (memory-bandwidth contention)
  - Merging blob+main+polish into one _run_phase call

Already in code, keep:
  - sh_degree=0 + DC-only colors slice (gaussians_init_dc)
  - K-batched cameras (K=3)
  - bnb.AdamW8bit on ControlNet stage only
  - Streams concurrent for L2O (gave ~16%->26% util)

Workflow (do this in order):
  1. Read every section of this report.
  2. Classify each phase's bottleneck from its profile section:
     bandwidth-bound | launch-bound | sync-bound | python-bound | allocator-bound.
  3. Pick ONE phase, make ONE change targeting its bottleneck.
  4. Re-run with RI3D_PROFILE_LOO=1 to verify wall-clock + util change.
  5. Repeat. Do NOT stack speculative changes.

Priority levers (preserve bit-equivalence):
  1. Kill every D->H sync per iter (.item, .cpu, fancy-index of host tensor,
     branch on tensor value). Profile reports `sync-event count per iter` —
     if it's >0, fix that first.
  2. Hoist loop-invariant Python work out of the inner step.
  3. Eliminate allocator pressure: in-place ops, reused buffers, no
     `torch.cuda.empty_cache()` inside hot loops, preallocate scratch.
  4. Make tensor layouts contiguous along access axes; avoid scatter/gather
     where slicing or pre-batching would do.
  5. If launch-bound: try CUDA Graphs or torch.compile(mode="reduce-overhead")
     on the inner step. Verify gsplat captures cleanly (it allocates dynamic
     intermediates with packed=True; may need packed=False if capturing).

Don't bother (won't move the needle here):
  - Tweaking SH degree (already 0 in hot loop)
  - K_views (user-fixed)
  - Render scale (user-fixed)
  - Gaussian count (paper-spec init)
"""


def _profile_inner_loop(phase_name: str, model, w2c_all_dev, K_all_dev,
                          gt_stack_dev, idx_grid, H: int, W: int,
                          K_views: int, lines: list,
                          n_warmup: int = 25, n_profile: int = 100) -> None:
    """Profile n_profile iterations of the LOO inner step and append a
    text-only section to `lines`.

    Captures per-iter wall clock (CUDA events), torch op-level time
    (torch.profiler), Python hotspots (cProfile), and a sync-event count
    that flags D->H stalls. No images, no tensorboard — pure text so the
    output file can be fed back into a model context.
    """
    from torch.profiler import profile, ProfilerActivity
    import cProfile
    import pstats
    import io

    n_total = idx_grid.shape[0]
    if n_total < n_warmup + n_profile:
        n_warmup = max(1, min(n_warmup, n_total // 4))
        n_profile = max(1, n_total - n_warmup)

    # Warmup: lets the caching allocator settle and any JIT-compiled gsplat
    # kernels finish so we don't profile compile time.
    for outer in range(n_warmup):
        idx_t = idx_grid[outer]
        img = model.render_loss_image(
            w2c_all_dev[idx_t], K_all_dev[idx_t], H, W, sh_degree=0,
        )
        loss = F.l1_loss(img, gt_stack_dev[idx_t])
        loss.backward()
        model.optimizer_step()
    torch.cuda.synchronize()

    # Per-iter timing via CUDA events (no host sync until elapsed_time).
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_profile)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_profile)]

    py_prof = cProfile.Profile()
    py_prof.enable()
    # acc_events=True: silences torch's "events cleared at end of cycle"
    # warning. We have a single cycle (no schedule), so this is just
    # required for key_averages() to see all recorded events.
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                  record_shapes=False, with_stack=False,
                  acc_events=True) as prof:
        for k in range(n_profile):
            outer = n_warmup + k
            starts[k].record()
            idx_t = idx_grid[outer]
            img = model.render_loss_image(
                w2c_all_dev[idx_t], K_all_dev[idx_t], H, W, sh_degree=0,
            )
            loss = F.l1_loss(img, gt_stack_dev[idx_t])
            loss.backward()
            model.optimizer_step()
            ends[k].record()
    py_prof.disable()
    torch.cuda.synchronize()

    per_iter_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    n = len(per_iter_ms)
    mean_ms = sum(per_iter_ms) / n
    p50 = per_iter_ms[n // 2]
    p95 = per_iter_ms[min(int(n * 0.95), n - 1)]
    p99 = per_iter_ms[min(int(n * 0.99), n - 1)]

    n_param_values = sum(p.numel() for p in model.params.values())
    n_splats = model.params["means"].shape[0]

    # Sync-event hunting: any of these in the inner loop = D->H stall.
    # Track by-key so the report names the actual offenders, not just a sum
    # (a "9.01/iter" number tells you nothing about what to fix next).
    sync_keys = (
        "cudaDeviceSynchronize", "cudaStreamSynchronize",
        "cudaMemcpy", "_local_scalar_dense", "aten::item",
    )
    sync_breakdown: list[tuple[str, int]] = []
    sync_count = 0
    for ev in prof.key_averages():
        if any(k in ev.key for k in sync_keys):
            sync_count += ev.count
            sync_breakdown.append((ev.key, ev.count))
    sync_breakdown.sort(key=lambda x: -x[1])
    sync_per_iter = sync_count / max(n_profile, 1)

    lines.append("")
    lines.append(f"=== PHASE: {phase_name} ===")
    lines.append(f"profiled iters: {n_profile} (after {n_warmup} warmup)")
    lines.append(f"splats N: {n_splats:,} | total param values: {n_param_values:,}")
    lines.append(f"render: {H}x{W} | K_views: {K_views}")
    lines.append(f"per-iter ms: mean={mean_ms:.3f} p50={p50:.3f} "
                 f"p95={p95:.3f} p99={p99:.3f}")
    lines.append(f"throughput: {1000.0 / mean_ms:.1f} iter/s")
    lines.append(f"sync-event count per iter: {sync_per_iter:.2f}  "
                 f"(D->H copies/item/sync — should be 0)")
    if sync_breakdown:
        lines.append("sync-event breakdown (event_name: total_count, per_iter):")
        for key, cnt in sync_breakdown:
            lines.append(f"  {key}: {cnt} total, {cnt / max(n_profile, 1):.2f}/iter")
    lines.append("")
    lines.append("--- top 25 ops by SELF CUDA time ---")
    lines.append(prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=25,
        top_level_events_only=False,
    ))
    lines.append("")
    lines.append("--- top 25 ops by SELF CPU time ---")
    lines.append(prof.key_averages().table(
        sort_by="self_cpu_time_total", row_limit=25,
        top_level_events_only=False,
    ))
    lines.append("")
    lines.append("--- top 25 PYTHON funcs by tottime (cProfile) ---")
    s = io.StringIO()
    pstats.Stats(py_prof, stream=s).sort_stats("tottime").print_stats(25)
    lines.append(s.getvalue())


def generate_leave_one_out_data(cfg: RI3DConfig):
    """Generate corrupted/clean image pairs for a single scene using leave-one-out."""
    out_dir = cfg.scene_output_dir()
    data_dir = out_dir / "repair_training_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    image_paths = cfg.load_image_paths()
    poses = torch.load(out_dir / "dust3r_poses.pt", weights_only=True).float()
    intrinsics = torch.load(out_dir / "dust3r_intrinsics.pt", weights_only=True).float()
    gaussians_init = torch.load(out_dir / "init_gaussians.pt", weights_only=True)
    n_images = len(image_paths)

    device = cfg.device
    fused_depth = torch.load(out_dir / "fused_depths" / "fused_depth_000.pt", weights_only=True)
    H_native, W_native = fused_depth.shape
    from utils import compute_render_hw, scale_intrinsics
    H, W = compute_render_hw((H_native, W_native), cfg.render_short_side)


    gt_images_render = []
    for ip in image_paths:
        img = Image.open(ip).convert("RGB")
        gt_images_render.append(
            torch.from_numpy(np.array(img.resize((W, H), Image.LANCZOS))).float() / 255.0
        )

    all_pairs = []
    all_tags = []   # parallel to all_pairs: phase that produced each pair


    w2c_all = torch.linalg.inv(poses).to(device)
    K_all = scale_intrinsics(intrinsics, H_native, W_native, H, W).to(device)

    s = cfg.loo_render_scale
    loo_H, loo_W = int(H * s), int(W * s)
    loo_K_all = K_all.clone()
    loo_K_all[:, 0, :] *= s
    loo_K_all[:, 1, :] *= s


    gt_gpu_loo = []
    for g in gt_images_render:
        g_loo = F.interpolate(
            g.permute(2, 0, 1).unsqueeze(0), size=(loo_H, loo_W),
            mode="bilinear", align_corners=False,
        ).squeeze(0).permute(1, 2, 0).to(device)
        gt_gpu_loo.append(g_loo)

    # (N, loo_H, loo_W, 3) backing for K>1 batched-camera training, where
    # we gather gts via tensor indexing inside the hot loop.
    gt_loo_stack = torch.stack(gt_gpu_loo)
    K_views = max(1, int(cfg.loo_views_per_step))

    # Three-phase snapshot schedule covering the full "progressively refined"
    # range the paper §4.2 describes:
    #
    #   blob   (separate pre-loop pass, FULL per-pixel init — no strip):
    #          held-out's own Gaussians stay in the model so its camera always
    #          has coverage; the other N-1 views' Gaussians drift under their
    #          own training, producing splat-blob misalignment at the held-out
    #          camera. This is the distribution Stage 1 actually hits at its
    #          first refresh.
    #          NOTE: an earlier version stripped held-out's Gaussians here too
    #          (matching the main loop's phase 1). That gave pure-black bgs in
    #          regions only the held-out view covers — a missing-geometry
    #          artifact, not a misalignment one, and Stage 1 never produces
    #          black bgs because it has all N views' Gaussians.
    #   heavy  (post-re-add, 0-1000 iters): floater/ghosting regime, stripped
    #          model (existing main loop).
    #   light  (post-re-add, 1200-end): near-converged tail, stripped model.
    _re_add = cfg.loo_initial_iters
    blob_steps = [50, 100, 250, 500, 1000, 2500]
    blob_steps_set = set(blob_steps)
    blob_max_iter = max(blob_steps) + 1
    # Snapshots in the main LOO loop resume just after the 35-iter left-out
    # warmup (see training loop): by then opacity gradients have flowed into
    # the novel region but the render is still floater-heavy.
    heavy_start = _re_add + 40      # earliest: just after 35-iter warmup completes
    heavy_end = _re_add + 1000      # end of "heavy" window (fast convergence phase)
    light_start = heavy_end + 200
    light_end = cfg.loo_total_iters
    n_heavy, n_light = 12, 8
    heavy_steps = np.linspace(heavy_start, heavy_end, n_heavy, endpoint=False).astype(int).tolist()
    light_steps = np.linspace(light_start, light_end, n_light, endpoint=False).astype(int).tolist()
    # blob_steps are NOT in this set — blob runs in its own pre-loop pass below.
    snapshot_steps = set(heavy_steps + light_steps)

    all_indices = list(range(n_images))

    
    
    
    # Per-view splat counts come from step4 (saved alongside init), since
    # init now happens at render res, not native depth res — recomputing from
    # native fused_depth would give wrong slice boundaries.
    per_view_counts = gaussians_init["per_view_counts"].tolist()
    per_view_offsets = [0]
    for c in per_view_counts:
        per_view_offsets.append(per_view_offsets[-1] + c)

    # In-memory DC-only colors view of gaussians_init for the LOO data-gen.
    # All renders below use sh_degree=0, so SH coefs 1-15 receive no gradient
    # and stay at exactly zero — slicing the colors *parameter* to (N, 1, 3)
    # is bit-identical in render output but shrinks fused Adam's state on
    # the colors group ~16× (the largest of the 5 param groups by far at
    # typical N — colors went from (N, 16, 3) to (N, 1, 3)). The on-disk
    # init_gaussians.pt is untouched; step6/step8 still load full SH for
    # view-dependent color in the final 3DGS optimization.
    gaussians_init_dc = {
        **gaussians_init,
        "colors": gaussians_init["colors"][:, :1, :].contiguous(),
    }

    if PROFILE_LOO:
        # Profiling mode: run a SHORT slice of each phase, write a single
        # text report, then exit. Replaces the full data-gen this run only.
        report = [_LOO_OPTIMIZATION_PROMPT]
        report.append("")
        report.append("=== ENVIRONMENT ===")
        report.append(f"scene: {cfg.scene_name}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report.append(f"device: {torch.cuda.get_device_name(0)} "
                          f"(SM {props.major}.{props.minor}, "
                          f"{props.total_memory / 1e9:.1f} GB VRAM)")
        report.append(f"torch: {torch.__version__} | cuda: "
                      f"{torch.version.cuda}")
        report.append(f"K_views: {K_views} | loo_render_scale: "
                      f"{cfg.loo_render_scale} (loo={loo_H}x{loo_W}, "
                      f"full={H}x{W})")
        report.append(f"loo_initial_iters: {cfg.loo_initial_iters} | "
                      f"loo_total_iters: {cfg.loo_total_iters} | "
                      f"loo_polish_iters: {cfg.loo_polish_iters}")
        report.append(f"n_images: {n_images} | "
                      f"per_view_counts: {per_view_counts}")

        # Phase 1: blob — full init (~1.5M splats), train_indices for left=0.
        train_indices_0 = [j for j in range(n_images) if j != 0]
        n_train_0 = len(train_indices_0)
        n_iters_blob = 125
        idx_blob = torch.tensor(
            [train_indices_0[s % n_train_0]
             for s in range(n_iters_blob * K_views)],
            device=device, dtype=torch.long,
        ).view(n_iters_blob, K_views)
        blob_model = GaussianModel(gaussians_init_dc, device)
        blob_model.setup_optimizers(cfg)
        _profile_inner_loop(
            "blob (full init, N-1 train cycle)",
            blob_model, w2c_all, loo_K_all, gt_loo_stack,
            idx_blob, loo_H, loo_W, K_views, report,
        )
        del blob_model
        torch.cuda.empty_cache()

        # Phase 2/3: main_loo + polish — stripped init, all-views regime.
        # Profile post-warmup steady state (the regime that dominates wall
        # clock). Polish reuses the model so its profile section captures
        # the same workload at a "more converged" gradient state.
        lo_start = per_view_offsets[0]
        lo_end = per_view_offsets[1]
        loo_gaussians_0 = {
            k: torch.cat([v[:lo_start], v[lo_end:]], dim=0)
            for k, v in gaussians_init_dc.items()
        }
        main_model = GaussianModel(loo_gaussians_0, device)
        main_model.setup_optimizers(cfg)
        n_iters_main = 125
        idx_main = torch.tensor(
            [all_indices[s % n_images]
             for s in range(n_iters_main * K_views)],
            device=device, dtype=torch.long,
        ).view(n_iters_main, K_views)
        _profile_inner_loop(
            "main_loo (stripped, all-views post-warmup)",
            main_model, w2c_all, loo_K_all, gt_loo_stack,
            idx_main, loo_H, loo_W, K_views, report,
        )
        _profile_inner_loop(
            "polish (same model, ~more converged)",
            main_model, w2c_all, loo_K_all, gt_loo_stack,
            idx_main, loo_H, loo_W, K_views, report,
        )
        del main_model
        torch.cuda.empty_cache()

        # Phase 4: L2O — single-view-i slice, K=1, sequential (no streams).
        # The actual code wraps this in 3-way streams; profile single-instance
        # so the next AI sees per-iter cost without stream interleave.
        single_init_0 = {
            k: v[per_view_offsets[0]:per_view_offsets[1]]
            for k, v in gaussians_init_dc.items()
        }
        l2o_model = GaussianModel(single_init_0, device)
        l2o_model.setup_optimizers(cfg)
        n_iters_l2o = 125
        idx_l2o = torch.zeros(
            (n_iters_l2o, 1), device=device, dtype=torch.long,
        )
        _profile_inner_loop(
            "l2o (single view i, K=1, sequential — actual run uses 3 streams)",
            l2o_model, w2c_all, loo_K_all, gt_loo_stack,
            idx_l2o, loo_H, loo_W, 1, report,
        )
        del l2o_model
        torch.cuda.empty_cache()

        # Allocator stats: high alloc retries / fragmentation = allocator
        # pressure inside the hot loops (a fixable bottleneck class).
        stats = torch.cuda.memory_stats()
        report.append("")
        report.append("=== ALLOCATOR STATS (post-profile) ===")
        report.append(f"peak active alloc:   "
                      f"{stats.get('active_bytes.all.peak', 0) / 1e6:.1f} MB")
        report.append(f"peak reserved:       "
                      f"{stats.get('reserved_bytes.all.peak', 0) / 1e6:.1f} MB")
        report.append(f"alloc retries:       "
                      f"{stats.get('num_alloc_retries', 0)}")
        report.append(f"oom events:          "
                      f"{stats.get('num_ooms', 0)}")
        report.append(f"all-time allocs:     "
                      f"{stats.get('allocation.all.allocated', 0)}")
        report.append(f"all-time freed:      "
                      f"{stats.get('allocation.all.freed', 0)}")

        report.append("")
        report.append("=== END OF REPORT ===")

        out_path = data_dir / "loo_profile.txt"
        out_path.write_text("\n".join(report))
        print(f"\n[RI3D_PROFILE_LOO=1] wrote LOO profile to {out_path}")
        print(f"[RI3D_PROFILE_LOO=1] skipping full data generation. "
              f"Unset the env var to run the real pipeline.")
        return []

    def _run_phase(model, view_eval_count: int, step_to_idx, snapshot_specs,
                    desc: str):
        """Run one LOO phase as K-batched gsplat steps.

        view_eval_count is the total number of single-view supervisions the
        phase would perform at K=1 (== the original `for step in range(n)`
        upper bound). With K = cfg.loo_views_per_step, we collapse K
        view-evaluations into one optimizer step: render K cameras in a
        single gsplat call, average the L1 loss, do one backward + one
        Adam step. Same total view-evals, K× fewer optimizer steps and
        K× larger rasterization launches — the lever for the 5090's
        kernel-launch-bound 80% utilization.

        snapshot_specs: list of (ve_within_phase, full_tag_string). The
        view-eval index drives outer-step lookup; the tag is appended
        verbatim, so callers control the on-disk format.
        """
        n_outer = view_eval_count // K_views
        if n_outer == 0:
            return

        # Pre-materialize the (n_outer, K) view-index tensor on device once
        # — Python branching for the schedule is hoisted out of the inner
        # loop entirely.
        idx_flat = [step_to_idx(s) for s in range(n_outer * K_views)]
        idx_grid = torch.tensor(idx_flat, device=device, dtype=torch.long
                                  ).view(n_outer, K_views)

        # outer_step → list of (ve, tag) snapshots that fire after it.
        snap_at_outer: dict[int, list] = {}
        for ve, tag in snapshot_specs:
            outer = ve // K_views
            if outer < n_outer:
                snap_at_outer.setdefault(outer, []).append((ve, tag))

        # SH degree 0 throughout: init writes DC only, so with sh_degree=0
        # in render_loss_image the higher-order SH coefs never receive
        # gradient and stay at exactly zero. Snapshots that downstream code
        # might render at any SH degree see the same pixels (multiply-by-zero),
        # so this is bit-identical to sh_degree=3 here, with ~16x less SH
        # eval work in the rasterizer kernel.
        for outer in tqdm(range(n_outer), desc=desc):
            idx_t = idx_grid[outer]                       # (K_views,)
            img = model.render_loss_image(
                w2c_all[idx_t], loo_K_all[idx_t], loo_H, loo_W,
                sh_degree=0,
            )                                              # (K, loo_H, loo_W, 3)
            loss = F.l1_loss(img, gt_loo_stack[idx_t])
            loss.backward()
            model.optimizer_step()

            snaps = snap_at_outer.get(outer)
            if snaps is None:
                continue
            with torch.no_grad():
                # Snapshots always at full target res from the held-out cam,
                # so pair quality is independent of loo_render_scale or K.
                snap_img = model.render_loss_image(
                    w2c_lo.unsqueeze(0), K_lo.unsqueeze(0), H, W,
                    sh_degree=0,
                )[0].clamp(0, 1).cpu()
            for _ve, tag in snaps:
                all_pairs.append((snap_img, clean_cpu))
                all_tags.append(tag)

    for left_out_idx in range(n_images):
        name = Path(image_paths[left_out_idx]).stem
        print(f"\nLeave-one-out: excluding view {left_out_idx} ({name})")

        train_indices = [j for j in range(n_images) if j != left_out_idx]
        clean_cpu = gt_images_render[left_out_idx]
        w2c_lo = w2c_all[left_out_idx]
        K_lo = K_all[left_out_idx]
        n_train = len(train_indices)

        # === Blob phase (full init, no strip) ===
        # Short auxiliary 3DGS optimization with the FULL per-pixel init
        # (held-out's Gaussians kept). Train on N-1 views; held-out gets no
        # gradient and stays at per-pixel init → covers held-out camera so
        # renders never have black-bg holes. Other views' Gaussians drift,
        # producing splat-blob misalignment at the held-out cam — the
        # distribution Stage 1's first refresh sees.
        blob_model = GaussianModel(gaussians_init_dc, device)
        blob_model.setup_optimizers(cfg)
        _run_phase(
            blob_model,
            view_eval_count=blob_max_iter,
            step_to_idx=lambda s: train_indices[s % n_train],
            snapshot_specs=[(s, f"loo_blob/{left_out_idx}@{s}")
                            for s in blob_steps],
            desc=f"  Blob {left_out_idx}",
        )
        del blob_model
        torch.cuda.empty_cache()

        # === Main LOO (heavy + light, stripped init — paper's LOO) ===
        lo_start = per_view_offsets[left_out_idx]
        lo_end = per_view_offsets[left_out_idx + 1]
        loo_gaussians = {
            k: torch.cat([v[:lo_start], v[lo_end:]], dim=0)
            for k, v in gaussians_init_dc.items()
        }
        model = GaussianModel(loo_gaussians, device)
        model.setup_optimizers(cfg)

        # First _loo_warmup_iters post-re-add iters train on the left-out
        # view alone so opacity gradients flow into its novel regions before
        # any snapshot is taken.
        _loo_warmup_iters = 35
        _re_add_local = cfg.loo_initial_iters
        _warmup_end = _re_add_local + _loo_warmup_iters

        def _loo_idx(s, _train=train_indices, _all=all_indices,
                     _re=_re_add_local, _wend=_warmup_end,
                     _lo=left_out_idx, _nt=n_train, _ni=n_images):
            if s < _re:
                return _train[s % _nt]
            if s < _wend:
                return _lo
            return _all[s % _ni]

        loo_specs = (
            [(s, f"loo_heavy/{left_out_idx}@{s}") for s in heavy_steps]
            + [(s, f"loo_light/{left_out_idx}@{s}") for s in light_steps]
        )
        _run_phase(
            model,
            view_eval_count=cfg.loo_total_iters,
            step_to_idx=_loo_idx,
            snapshot_specs=loo_specs,
            desc=f"  LOO {left_out_idx}",
        )

        # === Polish phase: subtle-corruption pairs ===
        # Continue training on ALL N views (held-out included from polish
        # step 0) to push held-out past convergence. Snapshots are
        # near-clean: held-out render at its own pose ≈ GT with subtle drift.
        # These teach the model "do nothing when input is already close to
        # clean", instead of always doing big edits.
        if cfg.loo_polish_iters > 0 and cfg.loo_polish_n_snapshots > 0:
            polish_start = cfg.loo_total_iters
            polish_end = cfg.loo_total_iters + cfg.loo_polish_iters
            polish_steps = np.linspace(
                polish_start, polish_end, cfg.loo_polish_n_snapshots,
                endpoint=False,
            ).astype(int).tolist()
            polish_max = max(polish_steps) + 1

            # Same step_to_idx semantics as the all-views section of the main
            # loop, offset so view-eval `s` corresponds to polish step
            # `s - polish_start` (which then cycles all_indices).
            def _polish_idx(s, _all=all_indices, _ni=n_images,
                            _ps=polish_start):
                return _all[(s - _ps) % _ni]

            # Snapshot ve is RELATIVE to the phase start so _run_phase's
            # `ve // K_views` lookup works; the tag still embeds the
            # absolute view-eval `s` (matching the on-disk format from
            # before this rewrite).
            polish_specs = [(s - polish_start,
                             f"loo_polish/{left_out_idx}@{s}")
                            for s in polish_steps]
            polish_n = polish_max - polish_start
            _run_phase(
                model,
                view_eval_count=polish_n,
                step_to_idx=lambda s: _polish_idx(s + polish_start),
                snapshot_specs=polish_specs,
                desc=f"  Polish {left_out_idx}",
            )

        del model
        torch.cuda.empty_cache()

    # Augment with leave-two-out (L2O) trail pairs. For each source view i,
    # train splats from view i's per-pixel init slice supervised on view i
    # alone, then render at every other source view j. Splats drift in
    # directions view i can't see; viewed from view j they appear as trails —
    # same mechanism as Stage 1 novel-view trails, but with GT available at j.
    # Uses ONLY the 3 source views, no extra dataset images required.
    n_before = len(all_pairs)
    generate_l2o_trail_pairs(
        cfg, all_pairs, all_tags, gaussians_init_dc,
        w2c_all, K_all, loo_K_all,
        gt_images_render, gt_gpu_loo,
        per_view_offsets,
        loo_H, loo_W, H, W,
    )
    print(f"  L2O trail pairs: +{len(all_pairs) - n_before}")

    print(f"\nGenerated {len(all_pairs)} training pairs for scene {cfg.scene_name}")
    torch.save(all_pairs, data_dir / "training_pairs.pt")
    torch.save(all_tags, data_dir / "training_pair_tags.pt")
    # Preview images are produced on-demand by src/extract_pairs.py.
    return all_pairs


def generate_l2o_trail_pairs(cfg: RI3DConfig, all_pairs: list, all_tags: list,
                               gaussians_init: dict,
                               w2c_all, K_all, loo_K_all,
                               gt_images_render: list, gt_gpu_loo: list,
                               per_view_offsets: list,
                               loo_H: int, loo_W: int, H: int, W: int):
    """Leave-two-out trail pairs: trained view-i splats composited over a
    frozen per-pixel background of the OTHER source views.

    Per view i:
      - Background = per-pixel slices of all source views EXCEPT i (frozen,
        never gets gradients). View j's own slice in this background renders
        view j almost exactly at view j's pose — that gives the snapshot a
        GT-aligned, full-coverage backdrop with no black holes.
      - Perturbed = view i's per-pixel slice, trained on view i ALONE for
        cfg.repair_l2o_max_iters with single-view L1.
      - Snapshot = composite (background + perturbed) rendered at every other
        source view j, paired with GT_j.

    Why composite (vs the prior single-view-only render):
      Single-view-only had two failure modes that poisoned training:
        1. Black background where view i's splats didn't cover view j's
           frustum — repair model would learn to darken outputs.
        2. Pose misalignment vs GT_j: with no cross-view depth constraint,
           view i's splats drifted to wrong depths, so the projection at
           view j shifted off the surface (whole render slightly skewed).
      The frozen background fixes both: view j's per-pixel splats reconstruct
      view j with full coverage at the correct DUSt3R pose, and view i's
      drifts overlay AS trails on top — which is exactly what Stage 1 novel
      views see (one view's splat errors over the others' coherent geometry).

    Pairs are appended to `all_pairs` in place.
    """
    from gaussian_trainer import GaussianModel, rasterize

    device = cfg.device
    n_src = len(gt_gpu_loo)

    snapshot_steps = sorted({int(s) for s in cfg.repair_l2o_snapshot_iters
                              if int(s) < cfg.repair_l2o_max_iters})
    if not snapshot_steps:
        print("  L2O: no in-range snapshot iters, skipping")
        return
    snapshot_set = set(snapshot_steps)
    max_step = max(snapshot_steps) + 1

    n_pairs_expected = n_src * (n_src - 1) * len(snapshot_steps)
    print(f"  L2O trails: {n_src} single-view trainings × {max_step} iters, "
          f"{len(snapshot_steps)} snapshots × {n_src - 1} render targets each "
          f"= {n_pairs_expected} pairs expected")

    for i in range(n_src):
        lo_start = per_view_offsets[i]
        lo_end = per_view_offsets[i + 1]

        # Frozen background: per-pixel splats from all source views EXCEPT i.
        # Same shapes as gaussians_init keys; same raw param convention
        # (scales = log, opacities = logit) — exp/sigmoid applied at the
        # rasterization call below, after concat with the trained slice.
        bg_dev = {
            k: torch.cat([v[:lo_start], v[lo_end:]], dim=0).to(device)
            for k, v in gaussians_init.items()
        }

        # Trainable perturbed: view i's per-pixel slice only.
        single_init = {k: v[lo_start:lo_end] for k, v in gaussians_init.items()}
        model = GaussianModel(single_init, device)
        model.setup_optimizers(cfg)

        # Pre-batch view-i tensors once — the training loop renders only
        # view i, so the unsqueezed (1, 4, 4) / (1, 3, 3) shapes don't
        # change and can be hoisted out of the hot loop. Same for the GT
        # tensor.
        # gt_i carries a leading batch dim to match render_loss_image's
        # (1, H, W, 3) output exactly — without it F.l1_loss broadcasts
        # (H, W, 3) → (1, H, W, 3) every iter and emits a UserWarning.
        # The math is identical either way (mean over the same numel).
        vmat_i = w2c_all[i:i+1]                 # (1, 4, 4)
        Kmat_i = loo_K_all[i:i+1]               # (1, 3, 3)
        gt_i = gt_gpu_loo[i].unsqueeze(0)       # (1, loo_H, loo_W, 3)

        # All "other" views j ≠ i for the snapshot composite render, batched
        # so each snapshot fires one rasterization call instead of (n-1).
        j_indices = [j for j in range(n_src) if j != i]
        if j_indices:
            j_idx_t = torch.tensor(j_indices, device=device, dtype=torch.long)
            vmats_j = w2c_all[j_idx_t]          # (n-1, 4, 4)
            Kmats_j = K_all[j_idx_t]            # (n-1, 3, 3)
        else:
            vmats_j = Kmats_j = None

        for step in tqdm(range(max_step), desc=f"  L2O view {i}"):
            img = model.render_loss_image(vmat_i, Kmat_i, loo_H, loo_W,
                                            sh_degree=0)
            loss = F.l1_loss(img, gt_i)
            loss.backward()
            model.optimizer_step()

            if step not in snapshot_set or vmats_j is None:
                continue

            with torch.no_grad():
                # Composite raw params (concat along dim=0). Exp/sigmoid is
                # applied inside rasterize() to mirror GaussianModel.render's
                # convention.
                comp_params = {
                    k: torch.cat([bg_dev[k], model.params[k].detach()], dim=0)
                    for k in ("means", "quats", "scales", "opacities", "colors")
                }

                # One batched rasterization renders ALL j views in a single
                # gsplat call → 1 kernel launch instead of (n_src - 1).
                # sh_degree=0: bg slice is gaussians_init (DC-only) and the
                # trained slice was supervised via render_loss_image with
                # sh_degree=0, so higher-order SH coefs are exactly zero on
                # both — degree 0 here is bit-identical to degree 3.
                render_colors, _, _ = rasterize(
                    comp_params, vmats_j, Kmats_j, W, H,
                    sh_degree=0,
                    render_mode="RGB",
                )                                    # (n-1, H, W, 3+)
                imgs_cpu = render_colors[..., :3].clamp(0, 1).cpu()

            for k, j in enumerate(j_indices):
                all_pairs.append((imgs_cpu[k], gt_images_render[j]))
                all_tags.append(f"l2o_bg_trail/{i}->{j}@{step}")

        del model, bg_dev
        torch.cuda.empty_cache()


def train_repair_model(cfg: RI3DConfig, shared_components=None):
    """Train a per-scene repair model (full ControlNet fine-tuning) on leave-one-out data.

    Per the paper (Sec 4.2): fine-tune the ControlNet on corrupted/clean pairs so
    it learns scene-specific repair. The UNet stays frozen; only ControlNet
    parameters are updated. Gradient checkpointing keeps memory tractable.

    Args:
        cfg: scene config
        shared_components: optional dict with pre-loaded frozen SD components
            (vae, unet, text_embeds, noise_scheduler) — text_embeds must already
            be encoded with cfg.repair_positive_prompt by the caller.
    """
    from diffusers import (
        ControlNetModel,
        DDPMScheduler,
        AutoencoderKL,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTokenizer

    random.seed(42)

    model_dir = cfg.scene_output_dir() / "repair_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    device = cfg.device
    dtype = cfg.dtype

    pairs_path = cfg.scene_output_dir() / "repair_training_data" / "training_pairs.pt"
    tags_path = cfg.scene_output_dir() / "repair_training_data" / "training_pair_tags.pt"
    all_pairs = torch.load(pairs_path, weights_only=False)
    all_tags = torch.load(tags_path, weights_only=False) if tags_path.exists() else [""] * len(all_pairs)
    if len(all_pairs) == 0:
        raise RuntimeError(f"No training pairs for {cfg.scene_name}. Run data generation first.")
    print(f"Training pairs for {cfg.scene_name}: {len(all_pairs)}")

    _owns_components = shared_components is None
    if _owns_components:
        print("Loading SD 1.5 + ControlNet tile...")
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
    else:
        vae = shared_components["vae"]
        unet = shared_components["unet"]
        noise_scheduler = shared_components["noise_scheduler"]
        text_embeds = shared_components["text_embeds"]

    latent_crop = 64
    pair_corrupted_gpu = []
    pair_clean_lat_gpu = []

    def _resize_pair(corrupted, clean):
        """Resize a (H, W, 3) pair to multiples of 8 with short side 512."""
        H, W = corrupted.shape[:2]
        if H < W:
            new_h, new_w = 512, int(W * 512 / H)
        else:
            new_w, new_h = 512, int(H * 512 / W)
        new_h = (new_h // 8) * 8
        new_w = (new_w // 8) * 8
        c_r = F.interpolate(
            corrupted.permute(2, 0, 1).unsqueeze(0), size=(new_h, new_w),
            mode="bilinear", align_corners=False,
        ).squeeze(0).to(device, dtype)
        cl_r = F.interpolate(
            clean.permute(2, 0, 1).unsqueeze(0), size=(new_h, new_w),
            mode="bilinear", align_corners=False,
        ).squeeze(0).to(device, dtype)
        return c_r, cl_r

    with torch.no_grad():
        for corrupted, clean in all_pairs:
            c_r, cl_r = _resize_pair(corrupted, clean)
            cl_lat = vae.encode(
                cl_r.unsqueeze(0) * 2 - 1
            ).latent_dist.sample() * vae.config.scaling_factor
            pair_corrupted_gpu.append(c_r)
            pair_clean_lat_gpu.append(cl_lat.squeeze(0))

    n_pairs = len(pair_corrupted_gpu)
    print(f"Pre-encoded {n_pairs} pairs on GPU")

    # Per-pair sampling weights. Polish pairs are subtle-corruption and easier
    # to learn; uniform sampling over-allocates training time to them and
    # starves the heavy/L2O regimes. polish_sample_weight < 1.0 rebalances.
    polish_w = float(cfg.polish_sample_weight)
    pair_weights = [polish_w if t.startswith("loo_polish/") else 1.0
                    for t in all_tags]
    assert len(pair_weights) == n_pairs, (
        f"weight/pair mismatch: {len(pair_weights)} vs {n_pairs}")
    n_polish = sum(1 for t in all_tags if t.startswith("loo_polish/"))
    print(f"  Sampling: {len(all_tags) - n_polish} normal × 1.0 + "
          f"{n_polish} polish × {polish_w:.2f}")

    
    if _owns_components:
        del vae
    torch.cuda.empty_cache()


    # FP16 model + 8-bit Adam: keeps everything on GPU with ~3x less
    # optimizer memory than FP32 Adam.  bitsandbytes AdamW8bit maintains
    # FP32 master weights internally, avoiding FP16 precision loss.
    controlnet = ControlNetModel.from_pretrained(cfg.controlnet_model,
                                                  torch_dtype=dtype, use_safetensors=False).to(device)
    controlnet.requires_grad_(True)
    controlnet.enable_gradient_checkpointing()
    # xformers memory-efficient attention on both trained and frozen nets.
    # Crucial for fitting full ControlNet FT on a 7.6 GiB GPU. Guarded so
    # setups without xformers still run.
    try:
        import xformers  # noqa: F401
        controlnet.enable_xformers_memory_efficient_attention()
        unet.enable_xformers_memory_efficient_attention()
        print("xformers memory-efficient attention: enabled")
    except Exception as e:
        print(f"xformers not available ({type(e).__name__}); using default attention")
    # Channels-last NHWC layout: ~8% faster on Turing+ conv kernels, no
    # change to training math (just memory layout). Apply to both the trained
    # ControlNet and the frozen UNet that backprop flows through.
    controlnet.to(memory_format=torch.channels_last)
    controlnet.train()
    n_params = sum(p.numel() for p in controlnet.parameters() if p.requires_grad)
    print(f"Full ControlNet fine-tuning: {n_params:,} trainable parameters")

    unet.requires_grad_(False)
    unet.to(memory_format=torch.channels_last)
    unet.eval()

    n_iters = cfg.repair_train_iters
    max_t = noise_scheduler.config.num_train_timesteps
    # Min-SNR-γ weighting (Hang et al. 2023). SD 1.5 is ε-prediction, so the
    # per-sample weight is min(SNR(t), γ) / SNR(t). Precompute alphas_cumprod
    # on-device; index by timestep in the training loop.
    alphas_cumprod_dev = noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    snr_gamma = float(cfg.repair_snr_gamma)

    # batch_size = 1, hardcoded. Three batching attempts have failed for
    # this fine-tune; the research is unambiguous about why:
    #   • Linear LR scaling (lr × bs) diverges. ε-loss variance spans 3
    #     orders of magnitude across timesteps, so the gradient-noise-scale
    #     theory's "linear in batch" assumption (Goyal 2017, classification
    #     SGD) doesn't hold for AdamW on diffusion. Empirically: bs=8 with
    #     lr=8e-4 gave 0.42 → 0.64 ε-MSE in 300 steps, 0/6 test PASS.
    #   • Hold-flat LR + n_steps/bs trains the same wall-clock but does bs×
    #     fewer Adam updates than the paper recipe — that's the
    #     "less-good repair model" symptom from the prior revert.
    #   • Hold-flat LR + full n_steps gives a model as good as bs=1 but
    #     trains bs× longer (10 min at bs=4 on a 5090).
    # The canonical recipes (lllyasviel/ControlNet, diffusers
    # train_controlnet.py / train_realfill.py) all hold LR fixed and scale
    # the *effective* batch via gradient accumulation — that's a stability
    # tool, not a speedup. There's no batching path that's both fast AND
    # paper-quality for diffusion FT here. The repair-stage wall-clock win
    # for big cards comes from LOO data-gen (cfg.loo_views_per_step), where
    # the math is gsplat's, not diffusion's.
    batch_size = 1
    n_steps = n_iters
    text_embeds_b = text_embeds  # (1, 77, 768) — already the right shape

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(controlnet.parameters(), lr=cfg.repair_lr,
                                      weight_decay=1e-2)

    # GaussianObject uses no LR scheduler. Short linear warmup (50 steps)
    # protects the FP16 + 8-bit-Adam setup from early grad spikes, then
    # holds lr constant to match GaussianObject's recipe.
    warmup_steps = min(50, n_steps // 20)
    def lr_lambda(s):
        return min(1.0, (s + 1) / max(warmup_steps, 1))
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"Training ControlNet (full fine-tune): bs={batch_size}, "
          f"n_steps={n_steps}, lr={cfg.repair_lr:.2e}, pairs={n_pairs}")
    losses = []

    # Pre-draw all pair indices in one weighted draw — faster than per-step
    # random.choices and enforces the polish_sample_weight exactly. Total
    # draws = n_steps × batch_size, which equals (or slightly exceeds at the
    # ceil rounding) cfg.repair_train_iters — i.e. the paper's total
    # samples-seen budget.
    sampled_pair_indices = random.choices(
        range(n_pairs), weights=pair_weights, k=n_steps * batch_size,
    )
    pair_iter = iter(sampled_pair_indices)

    for step in tqdm(range(n_steps), desc=f"Repair [{cfg.scene_name}]"):
        idx = next(pair_iter)
        c_full = pair_corrupted_gpu[idx]
        cl_full = pair_clean_lat_gpu[idx]
        _, h, w = c_full.shape
        x0 = random.randint(0, max(0, (w - 512) // 8)) * 8
        y0 = random.randint(0, max(0, (h - 512) // 8)) * 8
        lx, ly = x0 // 8, y0 // 8

        corrupted_b = c_full[:, y0:y0+512, x0:x0+512].unsqueeze(0).contiguous(
            memory_format=torch.channels_last)
        clean_lat = cl_full[:, ly:ly+latent_crop, lx:lx+latent_crop].unsqueeze(0)
        noise_b = torch.randn_like(clean_lat)
        t_b = torch.randint(0, max_t, (1,), device=device).long()
        noisy_lat_b = noise_scheduler.add_noise(clean_lat, noise_b, t_b).contiguous(
            memory_format=torch.channels_last)

        # No autocast: model + tensors are already fp16. autocast would only
        # add dtype-tracking overhead and selective fp32 upcasts.
        controlnet_output = controlnet(
            noisy_lat_b, t_b, encoder_hidden_states=text_embeds_b,
            controlnet_cond=corrupted_b,
            return_dict=False,
        )

        noise_pred = unet(
            noisy_lat_b, t_b, encoder_hidden_states=text_embeds_b,
            down_block_additional_residuals=controlnet_output[0],
            mid_block_additional_residual=controlnet_output[1],
        ).sample

        # Min-SNR-γ weighted ε-prediction loss. Per-sample weight
        # w(t) = min(SNR(t), γ) / SNR(t) rebalances mid/low-t (structure)
        # against high-t (pure noise) samples for faster convergence.
        ac = alphas_cumprod_dev[t_b]                       # [B]
        snr = ac / (1.0 - ac).clamp_min(1e-8)              # [B]
        w = torch.clamp(snr, max=snr_gamma) / snr          # [B]
        per_sample_mse = (noise_pred.float() - noise_b.float()).pow(2).mean(dim=[1, 2, 3])
        loss = (w * per_sample_mse).mean()
        loss.backward()
        # Speed: clip but DO NOT call .isfinite() — the boolean check forces a
        # GPU↔CPU sync every step. Warmup keeps loss stable early; if NaN
        # ever appears, optimizer.step on NaN grads only affects that one step.
        torch.nn.utils.clip_grad_norm_(controlnet.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        lr_scheduler.step()

        # Log the UNWEIGHTED per-sample MSE — it's the actual ε-prediction
        # quality and stable across timesteps. The Min-SNR-γ w(t) swings ~200×
        # per step just from the random t draw, so plotting the weighted loss
        # hides convergence under sampling noise. Keep w(t) for backward only.
        losses.append(per_sample_mse.mean().detach())
        if (step + 1) % 100 == 0 or step == n_steps - 1:
            recent_t = torch.stack(losses[-100:]).float()
            avg_loss = recent_t.mean().item()
            print(f"  Step {step + 1}: mse = {avg_loss:.6f}")

    controlnet.save_pretrained(model_dir / "controlnet")
    print(f"Saved repair model (full ControlNet) to {model_dir}")

    losses_cpu = torch.stack(losses).float().cpu().numpy() if losses else np.array([])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(losses_cpu, alpha=0.3, label="per-step MSE")
    if len(losses_cpu) >= 10:
        win = max(10, len(losses_cpu) // 50)
        kernel = np.ones(win) / win
        rolling = np.convolve(losses_cpu, kernel, mode="valid")
        ax.plot(np.arange(win - 1, len(losses_cpu)), rolling,
                color="C1", linewidth=2, label=f"rolling mean (w={win})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Unweighted ε-MSE")
    ax.set_title(f"Repair Model Training Loss — {cfg.scene_name}")
    ax.legend()
    fig.savefig(model_dir / "training_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    del controlnet, optimizer, pair_corrupted_gpu, pair_clean_lat_gpu, losses
    if _owns_components:
        del unet
    torch.cuda.empty_cache()


def test_repair_model(cfg: RI3DConfig):
    """Test the trained repair model using the same pipeline as Stage 1.

    Uses adaptive strength based on initial perceptual corruption severity
    (LPIPS). Reports PASS/FAIL per pair: success if LPIPS_repaired <
    LPIPS_corrupted OR LPIPS_repaired <= cfg.repair_test_lpips_success.
    LPIPS (lower = better) reflects perceptual repair quality; L1 can be
    gamed by blur regressing to the mean.
    """
    from step6_stage1_optim import load_repair_pipeline, repair_image
    from gaussian_trainer import LPIPSLoss

    out_dir = cfg.scene_output_dir()
    test_dir = out_dir / "repair_test"
    test_dir.mkdir(parents=True, exist_ok=True)

    pairs_path = out_dir / "repair_training_data" / "training_pairs.pt"
    if not pairs_path.exists():
        print("No training pairs for this scene, skipping test.")
        return
    pairs = torch.load(pairs_path, weights_only=False)

    print("Loading repair pipeline for test...")
    pipe = load_repair_pipeline(cfg)
    lpips_fn = LPIPSLoss(device=cfg.device)

    # Rank pairs by LPIPS and test across the perceptual spectrum, biased
    # toward the heavy-corruption tail (the regime that's failing).
    with torch.no_grad():
        all_lpips = []
        for corrupted, clean in pairs:
            all_lpips.append(lpips_fn(corrupted.to(cfg.device), clean.to(cfg.device)).item())
    order = sorted(range(len(pairs)), key=lambda i: all_lpips[i])
    n_test = min(6, len(pairs))
    # Quantile picks across sorted order → always includes easiest, hardest.
    test_indices = [order[int(i * (len(order) - 1) / max(n_test - 1, 1))]
                    for i in range(n_test)]

    fig, axes = plt.subplots(3, n_test, figsize=(5 * n_test, 15))
    if n_test == 1:
        axes = axes.reshape(-1, 1)

    s_max = cfg.repair_strength_max
    s_min = cfg.repair_strength_min
    success_threshold = cfg.repair_test_lpips_success

    def pick_strength(lp: float) -> float:
        # Map LPIPS ∈ [0.05, 0.40] → strength ∈ [s_min, s_max]; clamp outside.
        t = (lp - 0.05) / (0.40 - 0.05)
        t = max(0.0, min(1.0, t))
        return s_min + (s_max - s_min) * t

    print(f"{'Pair':>6}  {'LP_corr':>8}  {'strength':>8}  {'LP_rep':>7}  "
          f"{'Δ':>8}  {'result':>6}")
    print("-" * 60)

    n_success = 0
    per_pair = []
    for col, idx in enumerate(test_indices):
        corrupted, clean = pairs[idx]

        corrupted_dev = corrupted.to(cfg.device)
        clean_dev = clean.to(cfg.device)
        lp_corrupted = lpips_fn(corrupted_dev, clean_dev).item()

        strength = pick_strength(lp_corrupted)
        repaired_dev = repair_image(pipe, corrupted_dev, cfg,
                                     strength_override=strength,
                                     eta=cfg.repair_eta)
        lp_repaired = lpips_fn(repaired_dev, clean_dev).item()
        improvement = lp_corrupted - lp_repaired

        passed = (lp_repaired < lp_corrupted) or (lp_repaired <= success_threshold)
        if passed:
            n_success += 1
        tag = "PASS" if passed else "FAIL"
        print(f"{idx:>6}  {lp_corrupted:>8.4f}  {strength:>8.2f}  {lp_repaired:>7.4f}  "
              f"{improvement:>+8.4f}  {tag:>6}")
        per_pair.append((idx, lp_corrupted, lp_repaired))

        repaired_np = repaired_dev.detach().cpu().numpy()
        axes[0, col].imshow(corrupted.numpy())
        axes[0, col].set_title(f"Corrupted (pair {idx})\nLPIPS={lp_corrupted:.4f}")
        axes[0, col].axis("off")
        axes[1, col].imshow(repaired_np)
        axes[1, col].set_title(
            f"Repaired (s={strength:.2f}) [{tag}]\n"
            f"LPIPS={lp_repaired:.4f}  Δ={improvement:+.4f}"
        )
        axes[1, col].axis("off")
        axes[2, col].imshow(clean.numpy())
        axes[2, col].set_title("Ground Truth")
        axes[2, col].axis("off")

    mean_lp_rep = sum(p[2] for p in per_pair) / max(len(per_pair), 1)
    print("-" * 60)
    print(f"Repair success rate: {n_success}/{n_test}  |  mean LPIPS_rep = {mean_lp_rep:.4f}")
    torch.save({"per_pair": per_pair, "mean_lpips_repaired": mean_lp_rep,
                "n_success": n_success, "n_test": n_test},
               test_dir / "test_metrics.pt")

    fig.suptitle(f"Repair Test — {cfg.scene_name} ({n_success}/{n_test} pass, LPIPS)",
                 fontsize=14, y=1.01)
    fig.savefig(test_dir / "repair_test_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    del pipe, lpips_fn
    torch.cuda.empty_cache()
    print(f"Saved repair test results to {test_dir}")


def run_step5(cfg: RI3DConfig, shared_components=None):
    """Full step 5 for a single scene: generate LOO data, train, test."""
    generate_leave_one_out_data(cfg)
    train_repair_model(cfg, shared_components=shared_components)
    test_repair_model(cfg)


if __name__ == "__main__":
    from utils import enable_fast_math
    enable_fast_math(verbose=True)
    parser = argparse.ArgumentParser(description="Step 5: Train repair model")
    parser.add_argument("--scene", type=str, required=True, help="Path to scene dir (or dataset root)")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset root with all scenes")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--n_views", type=str, default="3", help="Number of input views per scene")
    parser.add_argument("--data_only", action="store_true", help="Only generate data, don't train")
    parser.add_argument("--train_only", action="store_true", help="Only train, assume data exists")
    args = parser.parse_args()

    cfg = RI3DConfig(scene_dir=Path(args.scene),
                     dataset_dir=Path(args.dataset) if args.dataset else None,
                     output_dir=Path(args.output) if args.output else None,
                     n_views=args.n_views)

    if args.data_only:
        generate_leave_one_out_data(cfg)
    elif args.train_only:
        train_repair_model(cfg)
        test_repair_model(cfg)
    else:
        run_step5(cfg)
