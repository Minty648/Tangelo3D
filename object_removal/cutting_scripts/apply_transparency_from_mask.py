#!/usr/bin/env python3
import argparse
from pathlib import Path
import cv2
import numpy as np


def ensure_same_size(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if mask.shape[:2] == (h, w):
        return mask
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def feather_alpha(alpha: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return alpha
    # Use Gaussian blur to soften edges
    r = int(radius) | 1
    a = cv2.GaussianBlur(alpha.astype(np.float32) / 255.0, (r, r), 0)
    a = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return a


def main():
    ap = argparse.ArgumentParser("Apply transparency from a binary mask")
    ap.add_argument("--image", required=True, help="Input image (RGB/BGR). Any format readable by OpenCV.")
    ap.add_argument("--mask", required=True, help="Binary mask image (white=mask, black=else).")
    ap.add_argument("--out", required=True, help="Output PNG with alpha channel.")
    ap.add_argument("--transparent-where", choices=["mask", "outside"], default="mask",
                    help="Which region becomes transparent: inside mask or outside mask.")
    ap.add_argument("--feather", type=int, default=0, help="Feather/blur alpha boundary by N pixels.")
    args = ap.parse_args()

    # Load inputs
    img_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {args.mask}")

    mask = ensure_same_size(img_bgr, mask)

    # Normalize mask to {0,255}
    mask_bin = (mask > 127).astype(np.uint8) * 255

    if args.transparent_where == "mask":
        # Mask region transparent
        alpha = 255 - mask_bin
    else:
        # Outside region transparent
        alpha = mask_bin

    if args.feather > 0:
        alpha = feather_alpha(alpha, args.feather)

    rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), rgba)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

