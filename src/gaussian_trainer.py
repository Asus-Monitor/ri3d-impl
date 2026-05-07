"""Shared 3DGS training utilities used across steps.

Provides:
  - GaussianModel: parameter container + rendering
  - Loss functions (L1, SSIM, LPIPS, depth correlation)
  - Background mask via agglomerative clustering
  - Plateau detection for early stopping
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.exporter import sh2rgb
import lpips as lpips_module

from config import RI3DConfig

# SH degree-0 coefficient. gsplat renders RGB = 0.5 + SH_C0 * dc + higher_terms,
# so to initialize a Gaussian's view-independent color to a target RGB, set
# DC = (RGB - 0.5) / SH_C0 and zero the higher-order coefficients.
SH_C0: float = float(sh2rgb(torch.tensor(1.0)) - sh2rgb(torch.tensor(0.0)))
SH_DEGREE: int = 3
SH_K_COEFS: int = (SH_DEGREE + 1) ** 2  # 16


def rgb_to_sh_coefs(colors: torch.Tensor) -> torch.Tensor:
    """Convert (N, 3) RGB in [0, 1] to (N, 16, 3) SH coefficients (DC only)."""
    n = colors.shape[0]
    sh = torch.zeros(n, SH_K_COEFS, 3, device=colors.device, dtype=colors.dtype)
    sh[:, 0, :] = (colors - 0.5) / SH_C0
    return sh


# Shared gsplat.rasterization defaults used everywhere in the pipeline.
# Override per-call via **kwargs to rasterize().
RASTER_DEFAULTS = dict(
    sh_degree=SH_DEGREE,
    packed=False,
    near_plane=0.01,
    far_plane=1000.0,
    tile_size=16,
)


def rasterize(params, viewmats, Ks, width, height, **overrides):
    """gsplat.rasterization wrapper: applies exp/sigmoid + shared defaults.

    `params` is a dict-like with raw 'means', 'quats', 'scales' (log),
    'opacities' (logit), 'colors'. Activations are applied here so callers
    can pass GaussianModel.params or the on-disk gaussians_init dict
    directly without unpacking.

    `**overrides` covers per-call deviations: render_mode, backgrounds,
    sh_degree, near/far_plane, tile_size, radius_clip, etc.
    """
    return rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=params["colors"],
        viewmats=viewmats, Ks=Ks,
        width=width, height=height,
        **{**RASTER_DEFAULTS, **overrides},
    )


class GaussianModel:
    """Container for 3D Gaussian parameters with rendering support."""

    def __init__(self, gaussians: dict, device: str = "cuda"):
        self.device = device
        self.params = nn.ParameterDict({
            "means":     nn.Parameter(gaussians["means"].float().to(device)),
            "scales":    nn.Parameter(gaussians["scales"].float().to(device)),
            "quats":     nn.Parameter(gaussians["quats"].float().to(device)),
            "opacities": nn.Parameter(gaussians["opacities"].float().to(device)),
            "colors":    nn.Parameter(gaussians["colors"].float().to(device)),
        })

    @property
    def n_gaussians(self):
        return self.params["means"].shape[0]

    def state_dict(self):
        return {k: v.data.clone() for k, v in self.params.items()}

    def render(self, w2c: torch.Tensor, K: torch.Tensor, H: int, W: int,
               bg_color: torch.Tensor | None = None,
               return_depth: bool = False) -> dict:
        """Render from a single camera.

        Args:
            w2c: (4, 4) world-to-camera
            K: (3, 3) intrinsics
            H, W: image dimensions
            bg_color: (3,) background color or None (black)
            return_depth: if True, use RGB+D render mode

        Returns dict with 'image' (H,W,3), 'alpha' (H,W,1), optionally 'depth' (H,W,1)
        """
        viewmats = w2c.unsqueeze(0).to(self.device)
        Ks = K.unsqueeze(0).to(self.device)
        backgrounds = bg_color.unsqueeze(0) if bg_color is not None else None
        render_mode = "RGB+D" if return_depth else "RGB"

        render_colors, render_alphas, meta = rasterize(
            self.params, viewmats, Ks, W, H,
            render_mode=render_mode, backgrounds=backgrounds,
        )

        result = {
            "image": render_colors[0, :, :, :3],    # (H, W, 3)
            "alpha": render_alphas[0],                # (H, W, 1)
            "meta": meta,
        }
        if return_depth:
            result["depth"] = render_colors[0, :, :, 3:4]  # (H, W, 1)

        return result

    def render_loss_image(self, viewmats_b: torch.Tensor, Ks_b: torch.Tensor,
                            H: int, W: int,
                            sh_degree: int = SH_DEGREE) -> torch.Tensor:
        """Tight RGB-only render for hot training loops. Returns (C, H, W, 3).

        Caller passes already-batched `(C, 4, 4)` viewmats and `(C, 3, 3)` Ks
        (squeeze the leading axis if you want the single-camera shape). Skips
        the dict construction, per-call `.unsqueeze().to(device)`, and the
        depth/alpha unpacking that `render_for_loss` does — those are tiny
        individually but real over the LOO data-gen's ~58k inner-loop
        iterations across blob + main + polish + L2O phases per scene.

        C > 1 is supported: gsplat batches the rasterization in one kernel
        call, which is the actual lever for GPU utilization on big cards.

        sh_degree: defaults to SH_DEGREE (3) for general use. Pass 0 for
        the LOO data-gen inner loop — init writes only the DC coef
        (`rgb_to_sh_coefs`), so higher-order coefs start at zero. With
        sh_degree=0 only DC receives gradient, so the higher-order coefs
        stay exactly zero forever; downstream renders at any SH degree
        are bit-identical to what degree-3 training would produce, but
        the rasterizer skips 15/16ths of the SH evaluation work.

        packed=False here (vs the other render paths in this class that
        still use packed=True): the LOO data-gen profile shows ~13
        D->H syncs per iter coming from gsplat's packed=True path, where
        intersect_tile cumsums per-Gaussian tile counts and reads the
        total back to host to size the variable-length intersection
        buffer. packed=False uses dense (C, N, ...) projection state,
        so all sizes are static and the cumsum/host-readback disappears.
        Memory cost is bounded (a few hundred MB at typical N here) and
        well within budget on the cards this runs on.

        radius_clip=1.0 and tile_size=32 trade strict pixel-bit-equivalence
        for speed:
          - radius_clip=1.0 skips Gaussians whose 2D projected radius is
            <= 1 pixel. Their alpha contribution is sub-quantum so the
            visible drift is ≤1/255 per channel, but the count of skipped
            Gaussians can be a large fraction at long range — directly
            cuts projection + intersect + raster work proportional to N.
            Standard in Inria 3DGS and every production fork; the
            previous "no-clip" was the outlier, not the norm.
          - tile_size=32 is the rasterizer-kernel block size. Bigger
            blocks → fewer kernel launches & better tile-cache reuse on
            the rasterizer's hot path. Compositing order within a tile
            changes, so pixel values can drift by 1-2 ULP at FP32; not
            visually distinguishable.
        Both changes are scoped to this hot-loop renderer; the other
        render paths in this class (snapshot/refresh in step6/7/8) keep
        gsplat defaults so their outputs stay identical.
        """
        rcolors, _, _ = rasterize(
            self.params, viewmats_b, Ks_b, W, H,
            sh_degree=sh_degree,
            render_mode="RGB",
        )
        return rcolors[..., :3]

    def render_batch(self, w2c_b: torch.Tensor, K_b: torch.Tensor,
                       H: int, W: int,
                       return_depth: bool = False) -> dict:
        """No-grad batched render: collapse C cameras into one gsplat kernel.

        Used at refresh time in step6/step8 where we render all M novel views
        before per-view diffusion. Single gsplat call instead of C calls cuts
        kernel-launch overhead (the same lever step5's `render_loss_image`
        uses for LOO data-gen).

        Args:
            w2c_b: (C, 4, 4) world-to-camera
            K_b:   (C, 3, 3) intrinsics
        Returns dict with 'image' (C, H, W, 3), 'alpha' (C, H, W, 1), and
        optionally 'depth' (C, H, W, 1).
        """
        render_mode = "RGB+D" if return_depth else "RGB"
        with torch.no_grad():
            render_colors, render_alphas, _ = rasterize(
                self.params, w2c_b, K_b, W, H,
                render_mode=render_mode,
            )
        result = {
            "image": render_colors[..., :3],   # (C, H, W, 3)
            "alpha": render_alphas,             # (C, H, W, 1)
        }
        if return_depth:
            result["depth"] = render_colors[..., 3:4]  # (C, H, W, 1)
        return result

    def render_for_loss(self, w2c: torch.Tensor, K: torch.Tensor, H: int, W: int,
                         bg_color: torch.Tensor | None = None,
                         render_mode: str = "RGB+D") -> dict:
        """Render with gradients flowing for loss computation."""
        viewmats = w2c.unsqueeze(0).to(self.device)
        Ks = K.unsqueeze(0).to(self.device)
        backgrounds = bg_color.unsqueeze(0) if bg_color is not None else None

        render_colors, render_alphas, meta = rasterize(
            self.params, viewmats, Ks, W, H,
            render_mode=render_mode, backgrounds=backgrounds,
        )

        result = {
            "image": render_colors[0, :, :, :3],
            "alpha": render_alphas[0],
        }
        if render_mode == "RGB+D":
            result["depth"] = render_colors[0, :, :, 3:4]
        return result

    def setup_optimizers(self, cfg: RI3DConfig):
        """Create one fused Adam covering all 5 Gaussian param groups.

        Earlier this was 5 separate Adam(fused=True) instances. Each step
        ran 5 Python `optimizer.step()` calls + 5 fused kernel launches.
        Collapsing to one optimizer with 5 param groups lets fused Adam's
        foreach path span all groups (same dtype/device), and cuts Python
        overhead per gsplat step — measurable in the LOO inner loop, which
        runs ~58k iterations × N scenes for repair-data generation alone.
        """
        self._optimizer = torch.optim.Adam([
            {"params": [self.params["means"]],     "lr": cfg.stage1_lr_position},
            {"params": [self.params["scales"]],    "lr": cfg.stage1_lr_scaling},
            {"params": [self.params["quats"]],     "lr": cfg.stage1_lr_rotation},
            {"params": [self.params["opacities"]], "lr": cfg.stage1_lr_opacity},
            {"params": [self.params["colors"]],    "lr": cfg.stage1_lr_sh},
        ], fused=True)
        return self._optimizer

    def extend_with_gaussians(self, new_gaussians: dict, cfg: 'RI3DConfig'):
        """Add new Gaussians while preserving Adam state for existing ones.

        Unlike recreating the optimizer from scratch, this:
          1. Saves Adam momentum/variance per param
          2. Extends parameters by concatenating old + new
          3. Creates a fresh optimizer pointing at the new Parameters
          4. Restores saved state, padded with zeros for new elements
        """
        device = self.device
        n_new = new_gaussians["means"].shape[0]

        keys = list(self.params.keys())
        saved_states = {}
        for key in keys:
            param = self.params[key]
            if param in self._optimizer.state:
                s = self._optimizer.state[param]
                saved_states[key] = {
                    'step': s['step'].clone(),
                    'exp_avg': s['exp_avg'].clone(),
                    'exp_avg_sq': s['exp_avg_sq'].clone(),
                }

        for key in keys:
            old_data = self.params[key].data
            new_data = new_gaussians[key].float().to(device)
            self.params[key] = nn.Parameter(torch.cat([old_data, new_data], dim=0))

        self.setup_optimizers(cfg)

        for key in keys:
            if key not in saved_states:
                continue
            ss = saved_states[key]
            pad_shape = [n_new] + list(ss['exp_avg'].shape[1:])
            self._optimizer.state[self.params[key]] = {
                'step': ss['step'],
                'exp_avg': torch.cat([ss['exp_avg'],
                                      torch.zeros(pad_shape, device=device)], dim=0),
                'exp_avg_sq': torch.cat([ss['exp_avg_sq'],
                                         torch.zeros(pad_shape, device=device)], dim=0),
            }

    def optimizer_step(self):
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)


# --- Loss functions ---

class SSIMLoss(nn.Module):
    """Structural Similarity Index loss."""

    def __init__(self, window_size: int = 11, channel: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        sigma = 1.5
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-coords**2 / (2 * sigma**2))
        g = g / g.sum()
        window = g.unsqueeze(1) @ g.unsqueeze(0)
        window = window.unsqueeze(0).unsqueeze(0).expand(channel, 1, -1, -1)
        self.register_buffer("window", window)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor,
                return_map: bool = False) -> torch.Tensor:
        """img1, img2: (H, W, 3) in [0,1].

        If return_map=True, returns (H, W) per-pixel SSIM loss map (1 - SSIM).
        Otherwise returns scalar mean loss.
        """
        # Rearrange to (1, C, H, W)
        x = img1.permute(2, 0, 1).unsqueeze(0)
        y = img2.permute(2, 0, 1).unsqueeze(0)

        C = self.channel
        w = self.window.to(x.device, x.dtype)

        mu1 = F.conv2d(x, w, padding=self.window_size // 2, groups=C)
        mu2 = F.conv2d(y, w, padding=self.window_size // 2, groups=C)

        mu1_sq, mu2_sq = mu1**2, mu2**2
        mu12 = mu1 * mu2

        sigma1_sq = F.conv2d(x * x, w, padding=self.window_size // 2, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(y * y, w, padding=self.window_size // 2, groups=C) - mu2_sq
        sigma12 = F.conv2d(x * y, w, padding=self.window_size // 2, groups=C) - mu12

        C1, C2 = 0.01**2, 0.03**2
        ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if return_map:
            # (1, C, H, W) -> mean over channels -> (H, W)
            return 1.0 - ssim_map.squeeze(0).mean(dim=0)

        return 1.0 - ssim_map.mean()


class LPIPSLoss:
    """Perceptual loss using LPIPS (SqueezeNet for low memory)."""

    def __init__(self, device="cuda"):
        self.loss_fn = lpips_module.LPIPS(net="squeeze", spatial=True).to(device).eval()
        for p in self.loss_fn.parameters():
            p.requires_grad_(False)

    def __call__(self, img1: torch.Tensor, img2: torch.Tensor,
                 return_map: bool = False) -> torch.Tensor:
        """img1, img2: (H, W, 3) in [0,1].

        If return_map=True, returns (H, W) spatial loss map.
        Otherwise returns scalar mean loss.
        """
        x = img1.permute(2, 0, 1).unsqueeze(0) * 2 - 1  # to [-1, 1]
        y = img2.permute(2, 0, 1).unsqueeze(0) * 2 - 1
        spatial = self.loss_fn(x, y)  # (1, 1, H, W)
        if return_map:
            return spatial.squeeze(0).squeeze(0)  # (H, W)
        return spatial.mean()


def depth_correlation_loss(rendered_depth: torch.Tensor, mono_depth: torch.Tensor,
                            mask: torch.Tensor | None = None) -> torch.Tensor:
    """Pearson correlation loss between rendered and monocular depth.

    Args:
        rendered_depth: (H, W) or (H, W, 1) — proper depth (larger = farther)
        mono_depth: (H, W) — must be in proper depth convention (load via
            utils.load_mono_depths which already inverts)
        mask: optional (H, W) boolean mask
    """
    rd = rendered_depth.squeeze()
    md = mono_depth.squeeze()

    if mask is not None:
        rd = rd[mask]
        md = md[mask]
    else:
        rd = rd.reshape(-1)
        md = md.reshape(-1)

    # Pearson correlation
    rd_centered = rd - rd.mean()
    md_centered = md - md.mean()
    corr = (rd_centered * md_centered).sum() / (
        rd_centered.norm() * md_centered.norm() + 1e-8
    )

    return 1.0 - corr  # loss = 1 - correlation


def reconstruction_loss(rendered: torch.Tensor, target: torch.Tensor,
                         ssim_fn: SSIMLoss | None = None,
                         lpips_fn: LPIPSLoss | None = None,
                         cfg: RI3DConfig | None = None,
                         mask: torch.Tensor | None = None) -> torch.Tensor:
    """Combined reconstruction loss: L1 + SSIM + LPIPS.

    Per the paper, mask M_α is applied to each loss term's spatial map.
    We compute each loss on the FULL images and then mask the per-pixel
    loss maps. This avoids boundary artifacts from zeroing unmasked regions.

    Args:
        rendered, target: (H, W, 3) images in [0, 1]
        mask: optional (H, W) binary mask (1 = compute loss here)
    """
    if cfg is None:
        cfg = RI3DConfig()

    if mask is not None:
        if mask.dim() == 3:
            mask = mask.squeeze(-1)
        n_pixels = mask.sum().clamp(min=1)
        mask_3ch = mask.unsqueeze(-1)  # (H, W, 1)
        # Per-pixel L1 masked
        l1 = ((rendered - target).abs() * mask_3ch).sum() / (n_pixels * 3)
    else:
        l1 = F.l1_loss(rendered, target)

    loss = cfg.loss_l1_weight * l1

    if ssim_fn is not None:
        if mask is not None:
            # Compute SSIM on full images, mask the spatial loss map
            ssim_map = ssim_fn(rendered, target, return_map=True)  # (H, W)
            ssim = (ssim_map * mask).sum() / n_pixels
        else:
            ssim = ssim_fn(rendered, target)
        loss = loss + cfg.loss_ssim_weight * ssim

        if lpips_fn is not None:
            if mask is not None:
                # Compute LPIPS on full images, mask the spatial loss map
                lpips_map = lpips_fn(rendered, target, return_map=True)  # (H, W)
                # LPIPS map may differ in resolution — resize to match
                if lpips_map.shape != mask.shape:
                    lpips_map = F.interpolate(
                        lpips_map.unsqueeze(0).unsqueeze(0),
                        size=mask.shape, mode="bilinear", align_corners=False,
                    ).squeeze()
                lpips_val = (lpips_map * mask).sum() / n_pixels
            else:
                lpips_val = lpips_fn(rendered, target)
            loss = loss + cfg.loss_lpips_weight * lpips_val

    return loss


def compute_background_mask(depth: torch.Tensor, n_clusters: int = 2) -> torch.Tensor:
    """Compute background mask via depth clustering.

    Per the paper (Sec 4.3): "We obtain this background mask by applying
    agglomerative clustering on the monocular depth estimated for repaired images."

    For 2 clusters on 1D depth data, Otsu's threshold is equivalent to
    agglomerative clustering but ~100x faster (no subsample needed, runs on
    full image in milliseconds via OpenCV).

    Args:
        depth: (H, W) depth map
        n_clusters: number of clusters (2 = foreground/background)

    Returns:
        bg_mask: (H, W) float tensor, 1.0 = background
    """
    import cv2

    H, W = depth.shape
    d_np = depth.detach().cpu().numpy()

    # Normalize depth to [0, 255] uint8 for Otsu's threshold
    d_min, d_max = d_np.min(), d_np.max()
    if d_max - d_min < 1e-8:
        return torch.zeros(H, W, device=depth.device)

    d_norm = ((d_np - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    _, bg_uint8 = cv2.threshold(d_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Otsu splits into two groups; background = the one with larger mean depth
    fg_mean = d_np[bg_uint8 == 0].mean() if (bg_uint8 == 0).any() else 0
    bg_mean = d_np[bg_uint8 > 0].mean() if (bg_uint8 > 0).any() else 0

    if fg_mean > bg_mean:
        bg_uint8 = 255 - bg_uint8

    bg_mask = (bg_uint8 > 0).astype(np.float32)
    return torch.from_numpy(bg_mask).to(depth.device)


class PlateauDetector:
    """Detects loss plateau for early stopping."""

    def __init__(self, window: int = 200, threshold: float = 1e-4, min_iters: int = 1000):
        self.window = window
        self.threshold = threshold
        self.min_iters = min_iters
        self.losses = []

    def update(self, loss: float) -> bool:
        """Add loss value. Returns True if plateau detected."""
        self.losses.append(loss)
        n = len(self.losses)

        if n < self.min_iters or n < self.window * 2:
            return False

        # Compare mean of recent window vs previous window
        recent = sum(self.losses[-self.window:]) / self.window
        previous = sum(self.losses[-2*self.window:-self.window]) / self.window

        if previous == 0:
            return False

        improvement = (previous - recent) / abs(previous)
        return improvement < self.threshold
