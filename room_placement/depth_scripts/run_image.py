#!/usr/bin/env python3
#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

import argparse
from pathlib import Path
import json

import numpy as np
import torch
import PIL.Image

from depth_pro import create_model_and_transforms, load_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="Path to input image")
    ap.add_argument("-o", "--out", default="depth_inv.png", help="Output PNG (inverse depth visualization)")
    ap.add_argument("--npy", default="", help="Optional output .npy path for raw depth (metric depth)")
    ap.add_argument("--meta", default="", help="Optional output meta JSON (recommended)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--fp16", action="store_true", help="Use float16 (recommended on GPU)")
    args = ap.parse_args()

    device = args.device
    precision = torch.half if (args.fp16 and device == "cuda") else torch.float32

    # Load model + transforms
    model, transform = create_model_and_transforms(device=device, precision=precision)
    model.eval()

    # Load image (and focal length in pixels IF available)
    image_path = Path(args.image)
    image, _, f_px = load_rgb(image_path)

    H, W = image.shape[:2]

    # Inference
    with torch.no_grad():
        pred = model.infer(transform(image), f_px=f_px)

    depth = pred["depth"].detach().cpu().numpy().squeeze()  # (H, W), meters

    # Save raw depth
    if args.npy:
        np.save(args.npy, depth)

    # Save inverse depth PNG
    depth_safe = np.clip(depth, 1e-6, None)
    inv = 1.0 / depth_safe
    inv_norm = (inv - inv.min()) / (inv.max() - inv.min() + 1e-8)
    png = (inv_norm * 255).astype(np.uint8)
    PIL.Image.fromarray(png).save(args.out)

    # ---- META OUTPUT ----
    if args.meta:
        meta = {
            "model": "DepthPro",
            "image_path": str(image_path),
            "image_width": int(W),
            "image_height": int(H),
            "depth_units": "meters",
            "device": device,
            "precision": "fp16" if precision == torch.half else "fp32",
            "has_f_px": f_px is not None,
            "f_px": float(f_px) if f_px is not None else None,
            "notes": (
                "f_px is only present if available from load_rgb (e.g. EXIF). "
                "If null, camera intrinsics must be approximated (e.g. HFOV search)."
            ),
            "outputs": {
                "depth_npy": str(Path(args.npy).resolve()) if args.npy else None,
                "depth_vis_png": str(Path(args.out).resolve()),
            },
        }

        meta_path = Path(args.meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved meta: {meta_path}")

    print(f"Saved: {args.out}")
    if args.npy:
        print(f"Saved: {args.npy}")


if __name__ == "__main__":
    main()
