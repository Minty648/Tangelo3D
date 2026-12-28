#!/usr/bin/env python3

"""
depthpro_depth.py

Run Apple Depth Pro on a single RGB image and save:
- metric depth as .npy
- optional inverse-depth PNG preview
- JSON metadata including f_px (if available) + image size (H,W)

Checkpoint handling:
- Prefer CLI:        --checkpoint <path>
- Else env var:      DEPTH_PRO_CHECKPOINT
- Else repo default: <repo_root>/models/depth_pro/depth_pro.pt

Then we copy/link it to: ./checkpoints/depth_pro.pt (relative to *current working dir*)
because DepthPro's internal code may load that relative path.
"""
#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import PIL.Image

from depth_pro import create_model_and_transforms, load_rgb


# -------------------------
# Checkpoint resolution
# -------------------------
def repo_root() -> Path:
    # depth_scripts/depthpro_depth.py -> parents[1] is repo root
    return Path(__file__).resolve().parents[1]


def resolve_checkpoint(cli_checkpoint: str) -> Path:
    # 1) CLI override
    if cli_checkpoint:
        return Path(cli_checkpoint).expanduser().resolve()

    # 2) Env override
    env = os.environ.get("DEPTH_PRO_CHECKPOINT", "").strip()
    if env:
        return Path(env).expanduser().resolve()

    # 3) Repo default
    return (repo_root() / "models" / "depth_pro" / "depth_pro.pt").resolve()


def ensure_depthpro_expected_checkpoint(checkpoint_src: Path) -> Path:
    """
    DepthPro (in your current install) tries to load: ./checkpoints/depth_pro.pt
    relative to the CURRENT WORKING DIRECTORY.

    We make sure that file exists by copying from checkpoint_src.
    Returns the path to the local checkpoint it will load.
    """
    if not checkpoint_src.exists():
        raise FileNotFoundError(f"DepthPro checkpoint not found: {checkpoint_src}")

    local_ckpt = (Path.cwd() / "checkpoints" / "depth_pro.pt").resolve()
    local_ckpt.parent.mkdir(parents=True, exist_ok=True)

    # Copy only if missing or clearly different
    if local_ckpt.exists():
        try:
            if local_ckpt.stat().st_size == checkpoint_src.stat().st_size:
                return local_ckpt
        except Exception:
            # if stat fails, just overwrite
            pass

    shutil.copyfile(checkpoint_src, local_ckpt)
    return local_ckpt


# -------------------------
# Main
# -------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to input image (jpg/png)")
    ap.add_argument("--out-npy", required=True, help="Output .npy path for metric depth")
    ap.add_argument("--out-png", default="", help="Optional inverse-depth PNG preview path")
    ap.add_argument("--out-json", default="", help="Optional JSON metadata output path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--fp16", action="store_true", help="Use float16 on GPU (recommended)")
    ap.add_argument(
        "--checkpoint",
        default="",
        help="Optional path to depth_pro.pt. Overrides DEPTH_PRO_CHECKPOINT and repo default.",
    )
    args = ap.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    out_npy = Path(args.out_npy).expanduser().resolve()
    out_npy.parent.mkdir(parents=True, exist_ok=True)

    out_png = Path(args.out_png).expanduser().resolve() if args.out_png else None
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)

    out_json = Path(args.out_json).expanduser().resolve() if args.out_json else None
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)

    device = args.device
    precision = torch.half if (args.fp16 and device == "cuda") else torch.float32

    # --- checkpoint wiring (prevents your FileNotFoundError) ---
    ckpt_src = resolve_checkpoint(args.checkpoint)
    ckpt_local = ensure_depthpro_expected_checkpoint(ckpt_src)

    print(f"[DEPTHPRO] CWD: {Path.cwd()}")
    print(f"[DEPTHPRO] Checkpoint source: {ckpt_src}")
    print(f"[DEPTHPRO] Checkpoint local (DepthPro expected): {ckpt_local}")

    # Load model + transforms
    model, transform = create_model_and_transforms(device=device, precision=precision)
    model.eval()

    # Load image + EXIF focal length if available
    image, _, f_px = load_rgb(image_path)

    # Inference
    with torch.no_grad():
        pred = model.infer(transform(image), f_px=f_px)

    depth = pred["depth"].detach().cpu().numpy().squeeze().astype(np.float32)  # (H,W)
    if depth.ndim != 2:
        raise RuntimeError(f"Expected depth to be HxW, got shape {depth.shape}")

    H, W = int(depth.shape[0]), int(depth.shape[1])

    np.save(out_npy, depth)
    print(f"[DEPTHPRO] Saved depth npy: {out_npy}  shape=({H},{W})")

    # Optional preview PNG (inverse depth)
    if out_png is not None:
        depth_safe = np.clip(depth, 1e-6, None)
        inv = 1.0 / depth_safe
        inv_norm = (inv - inv.min()) / (inv.max() - inv.min() + 1e-8)
        png = (inv_norm * 255).astype(np.uint8)
        PIL.Image.fromarray(png).save(out_png)
        print(f"[DEPTHPRO] Saved preview png: {out_png}")

    # Optional metadata JSON
    if out_json is not None:
        meta = {
            "image": str(image_path),
            "out_npy": str(out_npy),
            "H": H,
            "W": W,
            "f_px": None if f_px is None else float(f_px),
            "checkpoint_source": str(ckpt_src),
            "checkpoint_local": str(ckpt_local),
            "cwd": str(Path.cwd()),
            "device": device,
            "fp16": bool(args.fp16),
            "notes": (
                "DepthPro metric depth prediction. f_px is from EXIF if available. "
                "If f_px is null, downstream should use an HFOV prior."
            ),
        }
        out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[DEPTHPRO] Saved metadata json: {out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())