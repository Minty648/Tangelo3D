#!/usr/bin/env python3
"""
Select the nearest 'thing' instance using a depth map + panoptic segmentation.
Supports BOTH MiDaS (inverse depth) and DA3 (absolute depth).

After the changes here, load_depth() guarantees that for BOTH models:
    larger depth_norm value  => nearer object

DA3 depth maps are also auto-resized to match the panoptic mask resolution.
"""


from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, List

import cv2
import numpy as np


# ----------------------------
# Background labels
# ----------------------------
BACKGROUND_LABELS = {
    "wall", "floor", "ceiling", "window", "door", "blinds",
    "cabinet", "drawer", "countertop", "wall tile", "ceiling tile"
}


# ----------------------------
# Depth loading
# ----------------------------
def load_depth(depth_path: Path, *, inverse: bool, target_hw=None) -> np.ndarray:
    """
    Load a depth map from .npy and normalise it.

    Parameters
    ----------
    depth_path : Path
        Path to the .npy depth file.
    inverse : bool
        True  -> model produced *inverse* depth (e.g. MiDaS).
        False -> model produced *metric* depth (e.g. DA3).
    target_hw : (H, W) or None
        If given, depth is resized to match this spatial resolution.

    Returns
    -------
    depth_norm : np.ndarray
        Float32 array in [0, 1] where:
            **larger values always mean nearer objects**
        regardless of the original model (MiDaS or DA3).
    """
    depth = np.load(str(depth_path))

    if depth.ndim != 2:
        raise ValueError(f"Depth map must be 2D. Got shape {depth.shape}")

    depth = depth.astype(np.float32)

    # MiDaS = inverse depth → closer objects have HIGHER raw values.
    # DA3  = metric depth  → closer objects have LOWER raw values.
    #
    # We want, for BOTH models after this function:
    #     larger value  => nearer object
    #
    # Strategy:
    #   - If inverse=True (MiDaS): flip once here so nearer = larger.
    #   - Resize if needed.
    #   - Normalise to [0, 1].
    #   - If inverse=False (DA3): flip AFTER normalisation so nearer = larger.
    if inverse:
        # MiDaS: invert so nearer = larger
        depth = depth.max() - depth

    # Resize when using DA3 (because DA3 often outputs e.g. 336×504)
    if target_hw is not None and depth.shape != target_hw:
        print(f"[INFO] Resizing depth {depth.shape} -> {target_hw} to match panoptic resolution")
        depth = cv2.resize(depth, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)

    # Normalise to [0, 1]
    depth -= depth.min()
    ptp = depth.max()
    if ptp < 1e-8:
        raise ValueError("Depth map has no usable variance.")
    depth /= ptp

    if not inverse:
        # DA3 case: nearer had smaller values; flip so nearer = larger
        depth = 1.0 - depth

    return depth


# ----------------------------
# Load segmentation
# ----------------------------
def load_segments_json(json_path: Path) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("segments", data)


def encode_color_rgb(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0].astype(np.uint32) << 16) | \
           (rgb[..., 1].astype(np.uint32) << 8) | \
            rgb[..., 2].astype(np.uint32)


def load_panoptic_ids(mask_path: Path, segs: List[Dict]):
    mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if mask_bgr is None:
        raise FileNotFoundError(f"Cannot load panoptic mask: {mask_path}")

    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

    id_to_label = {}
    id_to_isthing = {}
    color_to_id = {}

    for s in segs:
        sid = int(s.get("id"))
        id_to_label[sid] = s.get("label", "")
        id_to_isthing[sid] = bool(s.get("isthing", True))

        col = s.get("color_rgb")
        if col:
            r, g, b = [int(c) & 255 for c in col]
            key = (r << 16) | (g << 8) | b
            color_to_id[key] = sid

    enc = encode_color_rgb(mask_rgb)
    uniq = np.unique(enc)

    lut = {c: color_to_id.get(int(c), 0) for c in uniq}

    flat = enc.ravel()
    id_map = np.array([lut[int(v)] for v in flat], dtype=np.int32).reshape(enc.shape)

    return id_map, id_to_label, id_to_isthing


# ----------------------------
# Scoring helpers
# ----------------------------
def is_background_label(name: str) -> bool:
    n = (name or "").lower()
    return any(k in n for k in BACKGROUND_LABELS)


def touches_border(mask: np.ndarray, margin=4) -> bool:
    h, w = mask.shape
    m = max(1, margin)
    return (
        mask[:m, :].any() or mask[h - m:, :].any() or
        mask[:, :m].any() or mask[:, w - m:].any()
    )


def edge_density(img_gray, mask):
    edges = cv2.Canny(img_gray, 80, 160)
    e = (edges > 0) & mask
    return float(e.sum()) / max(1, mask.sum())


def build_overlay(base_rgb, mask, color=(255, 0, 0), alpha=0.55):
    mask = mask.astype(bool)
    overlay = base_rgb.astype(np.float32).copy()
    overlay[mask] = (1 - alpha) * overlay[mask] + alpha * np.array(color)
    return overlay.astype(np.uint8)


# ----------------------------
# Instance selection
# ----------------------------
def select_best_instance(
    id_map, depth_norm, id_to_label, id_to_isthing,
    *,
    min_area_px, max_area_ratio, border_margin,
    min_depth_quantile, use_label_filter, things_only,
    img_gray, edge_weight,
):
    H, W = id_map.shape
    max_area_px = int(max_area_ratio * H * W)

    # depth_norm is in [0,1] with larger = nearer (for both MiDaS and DA3)
    depth_gate = float(np.quantile(depth_norm, min_depth_quantile))
    ids = [i for i in np.unique(id_map) if i != 0]

    best = None

    for sid in ids:
        mask = (id_map == sid)
        area = int(mask.sum())
        if area < min_area_px or area > max_area_px:
            continue

        label = id_to_label.get(sid, "")
        isthing = id_to_isthing.get(sid, True)

        if things_only and not isthing:
            continue

        if use_label_filter and is_background_label(label):
            continue

        if touches_border(mask, border_margin):
            continue

        vals = depth_norm[mask]
        if vals.size == 0:
            continue

        med = float(np.median(vals))
        p90 = float(np.percentile(vals, 90))

        # Filter out objects that are not "near enough"
        if med < depth_gate:
            continue

        # Higher med depth (nearer) + more edges is better; penalise very big areas.
        score = med + edge_weight * edge_density(img_gray, mask) - 0.05 * np.sqrt(area) / np.sqrt(H * W)

        info = dict(id=sid, label=label, isthing=isthing,
                    area=area, depth_median=med, depth_p90=p90, score=score)

        if best is None or score > best[0]:
            best = (score, mask, info)

    if best is None:
        raise RuntimeError("No valid instance found under current rules.")

    return best[1], best[2]


# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser("Select nearest object using depth + segmentation")

    ap.add_argument("--depth-npy", required=True)
    ap.add_argument("--panoptic-mask", required=True)
    ap.add_argument("--segments-json", required=True)
    ap.add_argument("--image")

    ap.add_argument("--out-mask", required=True)
    ap.add_argument("--out-overlay")

    ap.add_argument("--min-area-pixels", type=int, default=300)
    ap.add_argument("--max-area-ratio", type=float, default=0.20)
    ap.add_argument("--border-margin", type=int, default=6)
    ap.add_argument("--min-depth-quantile", type=float, default=0.70)

    ap.add_argument("--no-label-filter", action="store_true")
    ap.add_argument("--things-only", action="store_true")

    ap.add_argument("--edge-weight", type=float, default=0.15)

    # NEW: depth model type
    ap.add_argument(
        "--depth-model",
        choices=["midas", "da3"],
        default="midas",
        help="midas = inverse depth; da3 = metric depth",
    )

    return ap.parse_args()


# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()

    depth_path = Path(args.depth_npy)
    mask_path = Path(args.panoptic_mask)
    segs_path = Path(args.segments_json)

    segs = load_segments_json(segs_path)
    id_map, id_to_label, id_to_isthing = load_panoptic_ids(mask_path, segs)

    H, W = id_map.shape

    # Load & normalize depth (auto-resize for DA3).
    # After load_depth, depth_norm is in [0,1] with larger = nearer.
    depth_norm = load_depth(
        depth_path,
        inverse=(args.depth_model == "midas"),
        target_hw=(H, W),
    )

    # Load original image for overlay
    base_rgb = None
    img_gray = None
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(args.image)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (H, W):
            raise ValueError(f"Image size {img.shape[:2]} does not match panoptic {id_map.shape}")
        base_rgb = img
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Perform selection
    best_mask, best_info = select_best_instance(
        id_map=id_map,
        depth_norm=depth_norm,
        id_to_label=id_to_label,
        id_to_isthing=id_to_isthing,
        min_area_px=args.min_area_pixels,
        max_area_ratio=args.max_area_ratio,
        border_margin=args.border_margin,
        min_depth_quantile=args.min_depth_quantile,
        use_label_filter=not args.no_label_filter,
        things_only=args.things_only,
        img_gray=img_gray,
        edge_weight=args.edge_weight,
    )

    # Save mask
    out_mask = Path(args.out_mask)
    out_mask.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_mask), (best_mask.astype(np.uint8) * 255))

    # Save overlay
    if args.out_overlay and base_rgb is not None:
        out_overlay = Path(args.out_overlay)
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        overlay = build_overlay(base_rgb, best_mask)
        cv2.imwrite(str(out_overlay), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print("Nearest object info:")
    for k, v in best_info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
