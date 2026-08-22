"""
Render a single view from a Gaussian Splat PLY file exported by ReSplat.

Reads Gaussian parameters from the PLY and camera pose/intrinsics from
cameras.json (both produced by the --save_ply flag in infer_colmap.py).

Usage:
    python scripts/render_ply.py \
        --ply_path path/to/gaussians.ply \
        --cameras_json path/to/cameras.json \
        --output render.png \
        --width 960 --height 540 \
        [--camera_idx 0] [--near 0.01] [--far 200.0]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_ply(ply_path: str, device: str) -> dict:
    """Parse Gaussian parameters from a PLY file written by export_ply().

    Returns a dict with tensors on `device`:
        means      [G, 3]     Gaussian centres
        scales     [G, 3]     activation-applied scales
        rotations  [G, 4]     scalar-first unit quaternions
        opacities  [G]        opacity in (0, 1)
        colors     [G, d_sh, 3]  SH coefficients in gsplat layout
        sh_degree  int
    """
    vertex = PlyData.read(ply_path)["vertex"]

    means = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)

    opacities = torch.sigmoid(
        torch.tensor(np.array(vertex["opacity"], dtype=np.float32))
    )

    scales = torch.exp(
        torch.tensor(
            np.stack(
                [vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]], axis=1
            ).astype(np.float32)
        )
    )

    rotations = torch.tensor(
        np.stack(
            [vertex["rot_0"], vertex["rot_1"], vertex["rot_2"], vertex["rot_3"]], axis=1
        ).astype(np.float32)
    )

    f_dc = np.stack(
        [vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]], axis=1
    ).astype(np.float32)  # [G, 3]

    # Rest: find all f_rest_* fields, sort by their numeric suffix
    rest_names = [p.name for p in vertex.properties if p.name.startswith("f_rest_")]
    rest_names.sort(key=lambda s: int(s.split("_")[-1]))

    num_rest = len(rest_names)

    G = means.shape[0]
    if num_rest > 0:
        # f_rest stored channel-major: reshape [G, 3*(d_sh-1)] -> [G, 3, d_sh-1]
        f_rest = np.stack([np.array(vertex[n], dtype=np.float32) for n in rest_names], axis=1)
        d_sh = num_rest // 3 + 1
        f_rest = f_rest.reshape(G, 3, d_sh - 1)
    else:
        d_sh = 1
        f_rest = None

    # Reconstruct harmonics [G, 3, d_sh] then permute to [G, d_sh, 3] for gsplat
    harmonics = np.zeros((G, 3, d_sh), dtype=np.float32)
    harmonics[:, :, 0] = f_dc
    if f_rest is not None:
        harmonics[:, :, 1:] = f_rest
    colors = torch.tensor(harmonics).permute(0, 2, 1)  # [G, d_sh, 3]

    sh_degree = int(math.sqrt(d_sh)) - 1

    return {
        "means": torch.tensor(means).to(device),
        "scales": scales.to(device),
        "rotations": rotations.to(device),
        "opacities": opacities.to(device),
        "colors": colors.to(device),
        "sh_degree": sh_degree,
    }


def load_camera(cameras_json_path: str, camera_idx: int, width: int, height: int, device: str):
    """Load one camera from cameras.json.

    Returns (viewmat [4, 4], K [3, 3]) on `device`, both in pixel units.
    cameras.json uses extrinsics_kind="w2c", which is what gsplat rasterization
    expects for viewmats, so no inversion is needed.
    """
    with open(cameras_json_path) as f:
        cams = json.load(f)

    extrinsics = cams["extrinsics"]
    intrinsics = cams["intrinsics"]
    extrinsics_kind = cams.get("extrinsics_kind", "w2c")
    intrinsics_normalized = cams.get("intrinsics_normalized", True)

    n_cams = len(extrinsics)
    if camera_idx >= n_cams:
        raise ValueError(f"camera_idx {camera_idx} out of range — file has {n_cams} cameras")

    viewmat = torch.tensor(extrinsics[camera_idx], dtype=torch.float32)
    K = torch.tensor(intrinsics[camera_idx], dtype=torch.float32)

    # gsplat rasterization expects w2c viewmats; invert if stored as c2w
    if extrinsics_kind == "c2w":
        viewmat = torch.inverse(viewmat)

    if intrinsics_normalized:
        K = K.clone()
        K[0] *= width
        K[1] *= height

    return viewmat.to(device), K.to(device)


@torch.no_grad()
def render_gaussians(gaussians: dict, viewmat, K, width: int, height: int,
                     near: float, far: float) -> np.ndarray:
    """Rasterize Gaussians to an [H, W, 3] uint8 RGB image."""
    from gsplat.rendering import rasterization

    render_colors = rasterization(
        means=gaussians["means"],
        quats=gaussians["rotations"],
        scales=gaussians["scales"],
        opacities=gaussians["opacities"],
        colors=gaussians["colors"],
        sh_degree=gaussians["sh_degree"],
        viewmats=viewmat.unsqueeze(0),  # [1, 4, 4]
        Ks=K.unsqueeze(0),              # [1, 3, 3]
        width=width,
        height=height,
        near_plane=near,
        far_plane=far,
        eps2d=0.1,
        rasterize_mode="antialiased",
        packed=True,
        absgrad=False,
        sparse_grad=False,
        render_mode="RGB+ED",
        covars=None,
    )[0]  # returns (colors, alphas, meta); take colors [1, H, W, 4]

    # render_colors: [1, H, W, 4] (RGB + depth)
    color = render_colors[0, :, :, :3].clamp(0, 1).cpu().numpy()
    return (color * 255).astype(np.uint8)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render a view from a ReSplat Gaussian PLY file"
    )
    parser.add_argument("--ply_path", required=True, help="Path to gaussians.ply")
    parser.add_argument("--cameras_json", required=True, help="Path to cameras.json")
    parser.add_argument("--output", required=True, help="Output image path (PNG)")
    parser.add_argument("--camera_idx", type=int, default=0, help="Index into cameras.json")
    parser.add_argument("--width", type=int, required=True, help="Render width in pixels")
    parser.add_argument("--height", type=int, required=True, help="Render height in pixels")
    parser.add_argument("--near", type=float, default=0.01, help="Near plane distance")
    parser.add_argument("--far", type=float, default=200.0, help="Far plane distance")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading PLY from {args.ply_path}...")
    gaussians = load_ply(args.ply_path, args.device)
    G = gaussians["means"].shape[0]
    print(f"  {G:,} Gaussians, SH degree {gaussians['sh_degree']}")

    print(f"Loading camera {args.camera_idx} from {args.cameras_json}...")
    viewmat, K = load_camera(
        args.cameras_json, args.camera_idx, args.width, args.height, args.device
    )

    print(f"Rendering at {args.height}x{args.width}...")
    img = render_gaussians(
        gaussians, viewmat, K, args.width, args.height, args.near, args.far
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
