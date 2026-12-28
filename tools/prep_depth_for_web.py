#!/usr/bin/env python3
"""
prep_depth_for_web.py

Convert DepthPro depth .npy -> raw float32 .f32 + metadata .json

Output format:
- depth.f32 : float32 little-endian, row-major, shape (H, W)
- depth.json: {"width": W, "height": H, "units": "meters", ...}

Usage:
  python prep_depth_for_web.py --depth-npy "G:/.../depth.npy" --out-dir "G:/.../web_depth"

Notes:
- Assumes depth values are in METERS. If yours are in different units, convert before writing.
"""


from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth-npy", required=True, help="Path to depth .npy (H,W), float or convertible to float32")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--name", default="depth", help="Base name for outputs (default: depth)")
    args = ap.parse_args()

    depth_path = Path(args.depth_npy)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    depth = np.load(depth_path)

    if depth.ndim != 2:
        raise ValueError(f"Expected depth to be 2D (H,W). Got shape={depth.shape}")

    # Force float32
    depth_f32 = depth.astype(np.float32, copy=False)

    H, W = depth_f32.shape

    # Sanity stats
    valid = np.isfinite(depth_f32) & (depth_f32 > 0)
    n_valid = int(valid.sum())
    stats = {}
    if n_valid > 0:
        v = depth_f32[valid]
        stats = {
            "min_m": float(v.min()),
            "max_m": float(v.max()),
            "median_m": float(np.median(v)),
            "p90_m": float(np.percentile(v, 90)),
        }

    f32_path = out_dir / f"{args.name}.f32"
    json_path = out_dir / f"{args.name}.json"

    # Write raw float32 little-endian
    # numpy uses native endianness; ensure little-endian:
    depth_le = depth_f32.astype("<f4", copy=False)
    depth_le.tofile(f32_path)

    meta = {
        "width": int(W),
        "height": int(H),
        "units": "meters",
        "layout": "row-major",
        "dtype": "float32-le",
        "source": str(depth_path),
        "valid_pixels": n_valid,
        "stats": stats,
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Wrote:")
    print(" ", f32_path)
    print(" ", json_path)
    print("Meta:", meta)


if __name__ == "__main__":
    main()
