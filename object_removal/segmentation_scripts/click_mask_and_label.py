#!/usr/bin/env python3

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image

from segment_anything import sam_model_registry, SamPredictor
from transformers import CLIPProcessor, CLIPModel

LABELS = [
    "person","bottle","cup","mug","plate","bowl","kettle","toaster","knife","fork","spoon",
    "cutting board","bread","apple","orange","banana","bag","chair",
    "microwave","oven","refrigerator","sink",
    "cabinet","drawer","countertop","wall","floor","ceiling","window","door","blinds"
]

STRUCTURE = {"wall","floor","ceiling"}
OPENING = {"window","door"}
STUFF = {"cabinet","drawer","countertop","blinds"} | STRUCTURE | OPENING

def label_to_category(label: str) -> str:
    l = label.lower().strip()
    if l in STRUCTURE:
        return "structure"
    if l in OPENING:
        return "opening"
    if l in STUFF:
        return "stuff"
    return "thing"

def masked_crop(rgb: np.ndarray, mask: np.ndarray, pad: int = 8) -> Image.Image:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return Image.fromarray(rgb)
    x0, x1 = max(xs.min()-pad, 0), min(xs.max()+pad, rgb.shape[1]-1)
    y0, y1 = max(ys.min()-pad, 0), min(ys.max()+pad, rgb.shape[0]-1)
    crop = rgb[y0:y1+1, x0:x1+1].copy()
    m = mask[y0:y1+1, x0:x1+1]
    bg = crop.mean(axis=(0, 1), keepdims=True).astype(np.uint8)
    crop[~m] = (0.6 * bg + 0.4 * crop[~m]).astype(np.uint8)
    return Image.fromarray(crop)

def save_mask_png(mask: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = (mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_path), m)

def keep_component_under_click(mask: np.ndarray, u: int, v: int) -> np.ndarray:
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)
    h, w = mask.shape
    if not (0 <= u < w and 0 <= v < h):
        return mask
    if not mask[v, u]:
        return mask
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    click_label = labels[v, u]
    return (labels == click_label)

def fill_holes(mask: np.ndarray) -> np.ndarray:
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)
    inv = (~mask).astype(np.uint8)
    ff = inv.copy()
    cv2.floodFill(ff, None, (0, 0), 255)
    holes = (ff == 0)
    return mask | holes

def close_small_gaps(mask: np.ndarray, k: int = 3, iters: int = 1) -> np.ndarray:
    m = (mask.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=iters)
    return (m > 0)

def main():
    ap = argparse.ArgumentParser("Click → SAM masks → CLIP label/category")
    ap.add_argument("--image", required=True)
    ap.add_argument("--sam-checkpoint", required=True)
    ap.add_argument("--model-type", choices=["vit_h","vit_l","vit_b"], default="vit_h")
    ap.add_argument("--u", type=int, required=True)
    ap.add_argument("--v", type=int, required=True)

    ap.add_argument("--pos", nargs=2, action="append", default=[], metavar=("U","V"))  # NEW
    ap.add_argument("--neg", nargs=2, action="append", default=[], metavar=("U","V"))

    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--no-fill-holes", action="store_true")
    ap.add_argument("--close-k", type=int, default=3)
    ap.add_argument("--close-iters", type=int, default=1)
    args = ap.parse_args()

    dev = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else (args.device if args.device != "auto" else "cpu")
    )

    rgb = np.array(Image.open(args.image).convert("RGB"))
    H, W = rgb.shape[:2]
    if not (0 <= args.u < W and 0 <= args.v < H):
        raise SystemExit(f"Click (u,v)=({args.u},{args.v}) out of bounds for image {W}x{H}")

    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint).to(dev)
    predictor = SamPredictor(sam)

    with torch.inference_mode():
        predictor.set_image(rgb)

        points = [[args.u, args.v]]
        labels = [1]

        for pu, pv in args.pos:
            points.append([int(pu), int(pv)])
            labels.append(1)

        for nu, nv in args.neg:
            points.append([int(nu), int(nv)])
            labels.append(0)

        point_coords = np.array(points, dtype=np.float32)
        point_labels = np.array(labels, dtype=np.int32)

        masks, sam_scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True
        )

    processed = []
    for i in range(masks.shape[0]):
        seg = masks[i].astype(bool)
        seg = keep_component_under_click(seg, args.u, args.v)

        if not args.no_fill_holes:
            seg = fill_holes(seg)
            seg = close_small_gaps(seg, k=args.close_k, iters=args.close_iters)

        area = int(seg.sum())
        score = float(sam_scores[i])
        rank = score * (np.sqrt(area) if area > 0 else 0.0)

        processed.append({
            "orig_index": i,
            "seg": seg,
            "area": area,
            "sam_score": score,
            "rank": float(rank),
        })

    processed.sort(key=lambda d: d["rank"], reverse=True)

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    with torch.inference_mode():
        text_feats = clip.get_text_features(
            **proc(text=[f"a photo of a {t}" for t in LABELS], padding=True, return_tensors="pt").to(dev)
        )
        text_feats = torch.nn.functional.normalize(text_feats, dim=-1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for out_i, entry in enumerate(processed[:min(args.candidates, len(processed))]):
        seg = entry["seg"]
        area = entry["area"]

        crop = masked_crop(rgb, seg)

        with torch.inference_mode():
            img_in = proc(images=crop, return_tensors="pt").to(dev)
            img_feats = clip.get_image_features(**img_in)
            img_feats = torch.nn.functional.normalize(img_feats, dim=-1)
            sims = (img_feats @ text_feats.T).squeeze(0)

        top = torch.topk(sims, k=min(args.topk, len(LABELS)))
        sugg = []
        for j in range(top.indices.numel()):
            idx = int(top.indices[j].item())
            sugg.append({"label": LABELS[idx], "score": float(top.values[j].item())})

        best_label = sugg[0]["label"] if sugg else "object"
        best_cat = label_to_category(best_label)

        mask_path = out_dir / "masks" / f"cand_{out_i:02d}.png"
        save_mask_png(seg, mask_path)

        candidates.append({
            "candidate_index": out_i,
            "sam_orig_index": entry["orig_index"],
            "sam_score": entry["sam_score"],
            "rank": entry["rank"],
            "mask_path": str(mask_path),
            "area": int(area),
            "click_uv": [args.u, args.v],
            "pos_clicks": [[int(pu), int(pv)] for pu, pv in args.pos],
            "neg_clicks": [[int(nu), int(nv)] for nu, nv in args.neg],
            "clip_suggestions": sugg,
            "default_label": best_label,
            "default_category": best_cat
        })

    payload = {
        "image": str(Path(args.image).resolve()),
        "image_wh": [W, H],
        "model_type": args.model_type,
        "sam_checkpoint": str(Path(args.sam_checkpoint).resolve()),
        "click_uv": [args.u, args.v],
        "pos_clicks": [[int(pu), int(pv)] for pu, pv in args.pos],
        "neg_clicks": [[int(nu), int(nv)] for nu, nv in args.neg],
        "postprocess": {
            "keep_component_under_click": True,
            "fill_holes": (not args.no_fill_holes),
            "close_small_gaps": {"enabled": (not args.no_fill_holes), "k": int(args.close_k), "iters": int(args.close_iters)},
            "ranking": "sam_score * sqrt(area)"
        },
        "candidates": candidates
    }

    out_json = out_dir / "click_result.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved: {out_json}")
    for c in candidates:
        print(f"- cand {c['candidate_index']}: rank={c['rank']:.3f} sam={c['sam_score']:.3f} area={c['area']} label={c['default_label']} cat={c['default_category']} mask={c['mask_path']}")

if __name__ == "__main__":
    main()
