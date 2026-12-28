#!/usr/bin/env python3
"""
generate_gen3dsr_gt_depth.py

Generate a pixel-aligned metric Z-depth map from a Gen3DSR sceneobjgt mesh.

The output is intended for an oracle-depth ablation: use the GT depth map in
exactly the same Sim(3) localisation code that normally consumes DepthPro.

Gen3DSR sceneobjgt convention used here:
    X right, Y down, Z forward
Projection:
    u = cx + fx * X/Z
    v = cy + fy * Y/Z

With ray direction [(u-cx)/fx, (v-cy)/fy, 1], Open3D's t_hit is directly
camera Z depth because ray_direction.z == 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def load_raycast_scene(mesh_path: Path) -> o3d.t.geometry.RaycastingScene:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise RuntimeError(f"Could not load GT mesh: {mesh_path}")
    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor_mesh)
    return scene


def raycast_depth(
    scene: o3d.t.geometry.RaycastingScene,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    u, v = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    x = (u - np.float32(cx)) / np.float32(fx)
    y = (v - np.float32(cy)) / np.float32(fy)

    origins = np.zeros((height, width, 3), dtype=np.float32)
    directions = np.stack([x, y, np.ones_like(x)], axis=-1).astype(np.float32)
    rays = np.concatenate([origins, directions], axis=-1)

    result = scene.cast_rays(o3d.core.Tensor(rays))
    depth = result["t_hit"].numpy().astype(np.float32)
    depth[~np.isfinite(depth)] = np.nan
    depth[depth <= 0] = np.nan
    return depth


def main() -> None:
    p = argparse.ArgumentParser(
        description="Raycast Gen3DSR sceneobjgt geometry to a metric GT Z-depth .npy."
    )
    p.add_argument("--scene-id", required=True, help="e.g. 004191")
    p.add_argument(
        "--gt-root",
        default="E:/3D_FRONT/Gen3DSR/FRONT3D",
        help="Gen3DSR FRONT3D root containing sceneobjgt/.",
    )
    p.add_argument(
        "--image",
        default=None,
        help=(
            "Optional RGB image. If supplied, output depth is generated at this exact "
            "image size and the reference intrinsics are scaled accordingly."
        ),
    )
    p.add_argument("--output", default=None, help="Output .npy path.")

    # Gen3DSR reference camera / image dimensions used by the benchmark data.
    p.add_argument("--ref-width", type=int, default=1296)
    p.add_argument("--ref-height", type=int, default=968)
    p.add_argument("--fx", type=float, default=1168.0)
    p.add_argument("--fy", type=float, default=1168.0)
    p.add_argument("--cx", type=float, default=648.0)
    p.add_argument("--cy", type=float, default=484.0)
    args = p.parse_args()

    scene_id = str(args.scene_id).zfill(6)
    gt_root = Path(args.gt_root)
    mesh_path = gt_root / "sceneobjgt" / f"sceneobjgt_{scene_id}.ply"
    if not mesh_path.exists():
        raise FileNotFoundError(mesh_path)

    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as im:
            width, height = im.size
    else:
        image_path = None
        width, height = args.ref_width, args.ref_height

    sx = width / float(args.ref_width)
    sy = height / float(args.ref_height)
    fx = args.fx * sx
    fy = args.fy * sy
    cx = args.cx * sx
    cy = args.cy * sy

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(f"rgb_{scene_id}_depth_GT.npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== Gen3DSR GT depth generation ===")
    print("Scene ID       :", scene_id)
    print("GT mesh        :", mesh_path)
    print("Image          :", image_path if image_path else "<reference dimensions>")
    print("Output size    :", f"{width} x {height}")
    print("Scaled K       :")
    print(np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]))

    scene = load_raycast_scene(mesh_path)
    depth = raycast_depth(scene, width, height, fx, fy, cx, cy)
    np.save(out_path, depth)

    valid = np.isfinite(depth) & (depth > 0)
    n_valid = int(valid.sum())
    n_total = int(depth.size)
    coverage = 100.0 * n_valid / max(n_total, 1)

    meta = {
        "scene_id": scene_id,
        "source": "Gen3DSR sceneobjgt oracle depth",
        "gt_mesh": str(mesh_path.resolve()),
        "image": str(image_path.resolve()) if image_path else None,
        "width": width,
        "height": height,
        "reference_width": args.ref_width,
        "reference_height": args.ref_height,
        "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "invalid_value": "NaN",
        "valid_pixels": n_valid,
        "total_pixels": n_total,
        "coverage_pct": coverage,
    }
    if n_valid:
        vals = depth[valid]
        meta.update(
            {
                "depth_min_m": float(vals.min()),
                "depth_median_m": float(np.median(vals)),
                "depth_mean_m": float(vals.mean()),
                "depth_max_m": float(vals.max()),
            }
        )

    meta_path = out_path.with_name(out_path.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved depth     : {out_path.resolve()}")
    print(f"Saved metadata  : {meta_path.resolve()}")
    print(f"Valid GT pixels : {n_valid}/{n_total} ({coverage:.2f}%)")
    if n_valid:
        print(
            "Depth m          : "
            f"min={meta['depth_min_m']:.4f}, median={meta['depth_median_m']:.4f}, "
            f"mean={meta['depth_mean_m']:.4f}, max={meta['depth_max_m']:.4f}"
        )
    print("=== Done ===")


if __name__ == "__main__":
    main()
