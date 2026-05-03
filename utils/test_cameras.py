"""Visualize input + novel camera positions for a scene.

Usage (from project root):
    python utils/test_cameras.py garden bonsai
"""
import sys
from pathlib import Path

# Make src/ importable when run from project root or anywhere.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from step4_gaussian_init import compute_scene_center, generate_elliptical_cameras


def plot_cameras(input_poses, novel_c2w, scene_center, title, filename, mean_up=None):
    """Plot input and novel cameras: 3D + top-down + side views."""
    fig = plt.figure(figsize=(20, 14))
    ax = fig.add_subplot(221, projection='3d')

    for i in range(len(input_poses)):
        p = input_poses[i, :3, 3].numpy()
        fwd = input_poses[i, :3, 2].numpy() * 0.05  # +Z = forward in OpenCV
        up = -input_poses[i, :3, 1].numpy() * 0.03
        ax.scatter(*p, c='blue', s=100, marker='o', zorder=5)
        ax.quiver(*p, *fwd, color='blue', arrow_length_ratio=0.3, linewidth=2)
        ax.quiver(*p, *up, color='cyan', arrow_length_ratio=0.3, linewidth=1)
        ax.text(p[0], p[1], p[2], f'  in{i}', fontsize=9, color='blue')

    for i in range(len(novel_c2w)):
        p = novel_c2w[i, :3, 3].numpy()
        fwd = novel_c2w[i, :3, 2].numpy() * 0.05
        ax.scatter(*p, c='red', s=80, marker='^', zorder=5)
        ax.quiver(*p, *fwd, color='red', arrow_length_ratio=0.3, linewidth=2)
        ax.text(p[0], p[1], p[2], f'  n{i}', fontsize=9, color='red')

    sc = scene_center.numpy()
    ax.scatter(*sc, c='green', s=200, marker='*', zorder=10)
    ax.text(sc[0], sc[1], sc[2], '  scene', fontsize=10, color='green')

    cam_center = input_poses[:, :3, 3].mean(dim=0).numpy()
    ax.scatter(*cam_center, c='purple', s=100, marker='D')
    ax.text(cam_center[0], cam_center[1], cam_center[2], '  cam_ctr', fontsize=9, color='purple')

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title)

    all_pts = np.vstack([
        input_poses[:, :3, 3].numpy(),
        novel_c2w[:, :3, 3].numpy(),
        sc.reshape(1, 3),
    ])
    mid = all_pts.mean(axis=0)
    max_range = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2 * 1.2
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    if mean_up is not None:
        up = mean_up.numpy()
        fwd_proj = sc - cam_center
        fwd_proj = fwd_proj - np.dot(fwd_proj, up) * up
        fwd_proj = fwd_proj / (np.linalg.norm(fwd_proj) + 1e-8)
        right_proj = np.cross(up, fwd_proj)
        right_proj = right_proj / (np.linalg.norm(right_proj) + 1e-8)

        for ax_idx, (axis_name, vert_axis) in enumerate(
            [("Top-down (along up)", None),
             ("Side (height vs forward)", "fwd"),
             ("Side (height vs right)", "right")]
        ):
            ax_n = fig.add_subplot(2, 2, 2 + ax_idx)
            ax_n.set_title(axis_name)
            ax_n.grid(True, alpha=0.3)
            for poses, color, marker, prefix in [
                (input_poses, 'blue', 'o', 'in'),
                (novel_c2w, 'red', '^', 'n'),
            ]:
                for i in range(len(poses)):
                    p = poses[i, :3, 3].numpy()
                    if vert_axis is None:
                        x, y = np.dot(p, right_proj), np.dot(p, fwd_proj)
                    elif vert_axis == "fwd":
                        x, y = np.dot(p, fwd_proj), np.dot(p, up)
                    else:
                        x, y = np.dot(p, right_proj), np.dot(p, up)
                    ax_n.plot(x, y, marker, color=color, markersize=10 if color == 'blue' else 8)
                    ax_n.annotate(f'{prefix}{i}', (x, y), fontsize=8, color=color)
            if vert_axis is None:
                sx, sy = np.dot(sc, right_proj), np.dot(sc, fwd_proj)
            elif vert_axis == "fwd":
                sx, sy = np.dot(sc, fwd_proj), np.dot(sc, up)
            else:
                sx, sy = np.dot(sc, right_proj), np.dot(sc, up)
            ax_n.plot(sx, sy, 'g*', markersize=15)
            ax_n.annotate('scene', (sx, sy), fontsize=9, color='green')
            if vert_axis is None:
                ax_n.set_aspect('equal')

    fig.suptitle(title, fontsize=14)
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {filename}")


def load_scene_data(scene_name: str):
    """Load poses + scene center for a scene from output/<scene>/."""
    out_dir = _PROJECT_ROOT / "output" / scene_name
    poses = torch.load(out_dir / "dust3r_poses.pt", weights_only=True).float()
    gaussians = torch.load(out_dir / "init_gaussians.pt", weights_only=True)
    scene_center = compute_scene_center(poses, gaussians["means"])
    return poses, scene_center


def test_scene(scene_name: str):
    print(f"\n=== Testing {scene_name} ===")
    poses, scene_center = load_scene_data(scene_name)

    positions = poses[:, :3, 3]
    cam_center = positions.mean(dim=0)
    mean_up = -poses[:, :3, 1].mean(dim=0)
    mean_up = mean_up / mean_up.norm()

    print(f"Scene center: {scene_center.tolist()}")
    print(f"Camera center: {cam_center.tolist()}")
    print(f"Mean up: {mean_up.tolist()}")

    for i in range(len(poses)):
        p = positions[i]
        height = ((p - scene_center) @ mean_up).item()
        print(f"Input cam {i}: pos={p.tolist()}, height_above_scene={height:.4f}")

    novel_c2w = generate_elliptical_cameras(poses, 8, scene_center)

    for j in range(len(novel_c2w)):
        p = novel_c2w[j, :3, 3]
        height = ((p - scene_center) @ mean_up).item()
        dist = (p - scene_center).norm().item()
        print(f"Novel cam {j}: pos={p.tolist()}, height={height:.4f}, dist={dist:.3f}")

    out_path = _PROJECT_ROOT / f"test_cameras_{scene_name}.png"
    plot_cameras(poses, novel_c2w, scene_center,
                 f"{scene_name} — Camera Layout", str(out_path),
                 mean_up=mean_up)


if __name__ == "__main__":
    scenes = sys.argv[1:] if len(sys.argv) > 1 else ["garden", "bonsai"]
    for scene in scenes:
        test_scene(scene)
