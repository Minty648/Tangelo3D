# depth_scripts/da3_large_depth.py

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from depth_anything_3.api import DepthAnything3


def save_depth(depth: np.ndarray, npy_path: Path, png_path: Path) -> None:
    """
    Save depth as float32 .npy and an 8-bit visualisation PNG.
    """
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    # save raw depth
    np.save(npy_path, depth.astype(np.float32))

    # make a nice visualisation (0–255)
    d = depth.copy().astype(np.float32)
    # remove NaNs / infs
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    # normalise
    d_min = d.min()
    d_max = d.max()
    if d_max > d_min:
        d = (d - d_min) / (d_max - d_min)
    else:
        d = np.zeros_like(d, dtype=np.float32)

    # optional: invert so nearer = brighter (tweak if you prefer)
    d = 1.0 - d

    png = (d * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(png, mode="L").save(png_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Depth Anything 3 (DA3-LARGE) depth wrapper: outputs .npy and .png"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Path to a single image OR a folder of images",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="(Unused, kept for compatibility with main.py)",
    )
    parser.add_argument(
        "--png-dir",
        required=True,
        help="Folder where depth PNGs will be written",
    )
    parser.add_argument(
        "--npy-dir",
        required=True,
        help="Folder where depth NPYs will be written",
    )
    args = parser.parse_args()

    in_path = Path(args.input_dir)
    png_dir = Path(args.png_dir)
    npy_dir = Path(args.npy_dir)

    # Collect images
    if in_path.is_dir():
        imgs = sorted(
            [
                p
                for p in in_path.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
            ]
        )
    else:
        imgs = [in_path]

    if not imgs:
        print(f"[DA3] No images found in {in_path}")
        return

    # Load model once
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DA3] Loading DepthAnything3 DA3-LARGE on {device} ...")
    model = DepthAnything3.from_pretrained("depth-anything/DA3-LARGE")
    model = model.to(device)
    model.eval()
    print("[DA3] Model loaded.")

    # Inference – DepthAnything3 can take a list of paths
    image_paths = [str(p) for p in imgs]
    print(f"[DA3] Running inference on {len(image_paths)} image(s)...")

    with torch.no_grad():
        prediction = model.inference(image_paths)

    # prediction.depth: [N, H, W] float32
    depths = prediction.depth  # should be a numpy array or torch tensor

    if isinstance(depths, torch.Tensor):
        depths = depths.cpu().numpy()

    # Save each depth map
    for img_path, depth in zip(imgs, depths):
        stem = img_path.stem
        npy_path = npy_dir / f"{stem}_depth_DA3_LARGE.npy"
        png_path = png_dir / f"{stem}_depth_DA3_LARGE.png"

        print(f"[DA3] Saving depth for {img_path.name} ->")
        print(f"       NPY: {npy_path}")
        print(f"       PNG: {png_path}")

        save_depth(depth, npy_path, png_path)

    print("[DA3] All depths saved successfully.")


if __name__ == "__main__":
    main()
