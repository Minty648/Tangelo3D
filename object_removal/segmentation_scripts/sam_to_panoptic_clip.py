#!/usr/bin/env python3

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

import numpy as np, torch, cv2
from PIL import Image

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from transformers import CLIPProcessor, CLIPModel

# ------- labels (edit for your domain) -------
LABELS = [
    # things
    "person","bottle","cup","mug","plate","bowl","kettle","toaster","knife","fork","spoon",
    "cutting board","bread","apple","orange","banana","bag","chair",
    # appliances (things)
    "microwave","oven","refrigerator","sink",
    # stuff
    "cabinet","drawer","countertop","wall","floor","ceiling","window","door","blinds"
]
STUFF = {"cabinet","drawer","countertop","wall","floor","ceiling","window","door","blinds"}

# Added: finer categories for your tool + consistent metadata
STRUCTURE = {"wall", "floor", "ceiling"}
OPENING = {"window", "door"}

def label_to_category(label: str) -> str:
    lab = label.lower().strip()
    if lab in STRUCTURE:
        return "structure"
    if lab in OPENING:
        return "opening"
    if lab in STUFF:
        return "stuff"
    return "thing"

def color_from_id(i:int):
    h = hashlib.md5(str(i).encode()).hexdigest()
    c = np.array([int(h[j:j+2],16) for j in (0,2,4)],dtype=np.uint8)
    return np.maximum(c,50)

def masked_crop(rgb:np.ndarray, mask:np.ndarray, pad:int=8)->Image.Image:
    ys, xs = np.where(mask)
    if xs.size==0: 
        return Image.fromarray(rgb)
    x0,x1 = max(xs.min()-pad,0), min(xs.max()+pad, rgb.shape[1]-1)
    y0,y1 = max(ys.min()-pad,0), min(ys.max()+pad, rgb.shape[0]-1)
    crop = rgb[y0:y1+1, x0:x1+1].copy()
    m = mask[y0:y1+1, x0:x1+1]
    # de-emphasize background outside the mask
    bg = crop.mean(axis=(0,1), keepdims=True).astype(np.uint8)
    crop[~m] = (0.6*bg + 0.4*crop[~m]).astype(np.uint8)
    return Image.fromarray(crop)

def main():
    ap = argparse.ArgumentParser("SAM → Panoptic via CLIP")
    ap.add_argument("--image", required=True)
    ap.add_argument("--sam-checkpoint", required=True)
    ap.add_argument("--model-type", choices=["vit_h","vit_l","vit_b"], default="vit_h")
    ap.add_argument("--out-overlay", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--min-area", type=int, default=400)        # drop tiny masks
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device=="auto" and torch.cuda.is_available()) else args.device if args.device!="auto" else "cpu")
    rgb = np.array(Image.open(args.image).convert("RGB"))
    H,W = rgb.shape[:2]

    # --- SAM masks ---
    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint).to(dev)
    gen = SamAutomaticMaskGenerator(
        sam,
        #This was initially 32 and was crashing on some images.
        points_per_side=32,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
        crop_n_layers=0,
        min_mask_region_area=0
    )
    with torch.inference_mode():
        masks = gen.generate(rgb)

    # --- CLIP text embeds ---
    # Force safetensors to avoid torch.load() gating (torch>=2.6) in transformers
    clip = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        use_safetensors=True,
    ).to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.inference_mode():
        text_feats = clip.get_text_features(
            **proc(
                text=[f"a photo of a {t}" for t in LABELS],
                padding=True,
                return_tensors="pt"
            ).to(dev)
        )
        text_feats = torch.nn.functional.normalize(text_feats, dim=-1)

    # --- score & label each mask ---
    items = []
    for m in sorted(masks, key=lambda d: d.get("area",0), reverse=True):
        seg = m["segmentation"].astype(bool)
        if seg.sum() < args.min_area: 
            continue
        crop = masked_crop(rgb, seg)
        with torch.inference_mode():
            img_in = proc(images=crop, return_tensors="pt").to(dev)
            img_feats = clip.get_image_features(**img_in)
            img_feats = torch.nn.functional.normalize(img_feats, dim=-1)
            sims = (img_feats @ text_feats.T).squeeze(0)
            topk = torch.topk(sims, k=1)
            idx = int(topk.indices[0].item())
            label = LABELS[idx]
            score = float(topk.values[0].item())

        items.append({"mask": seg, "area": int(seg.sum()), "label": label, "score": score})

    # --- build panoptic maps (paint non-overlapping, merge stuff) ---
    pan_ids = np.zeros((H,W), dtype=np.int32)
    segments = []
    next_id = 1

    # 1) paint things first (by score*area), ensure non-overlap
    for it in sorted(
        [x for x in items if x["label"] not in STUFF],
        key=lambda x: (x["score"]*np.sqrt(x["area"])),
        reverse=True
    ):
        m = it["mask"] & (pan_ids==0)
        if m.sum()==0: 
            continue
        pan_ids[m] = next_id

        cat = label_to_category(it["label"])
        segments.append({
            "id": next_id,
            "label": it["label"],
            "category": cat,
            "label_source": "clip",
            "isthing": True,
            "score": it["score"],
            "area": int(m.sum())
        })
        next_id += 1

    # 2) merge stuff by label
    for lab in sorted(STUFF):
        masks_lab = [x["mask"] for x in items if x["label"]==lab]
        if not masks_lab: 
            continue
        merged = np.any(np.stack(masks_lab,axis=0), axis=0)
        merged &= (pan_ids==0)
        if merged.sum()==0: 
            continue
        pan_ids[merged] = next_id

        cat = label_to_category(lab)
        segments.append({
            "id": next_id,
            "label": lab,
            "category": cat,
            "label_source": "clip",
            "isthing": False,
            "score": 1.0,
            "area": int(merged.sum())
        })
        next_id += 1

    # --- save overlay + json ---
    color = np.zeros((H,W,3), dtype=np.uint8)
    for s in segments:
        col = color_from_id(s["id"])
        color[pan_ids==s["id"]] = col
        s["color_rgb"] = col.tolist()

    # Also save a pure colorized panoptic mask next to the overlay for downstream pipelines
    try:
        out_overlay_path = Path(args.out_overlay)
        mask_sibling = out_overlay_path.with_name(out_overlay_path.stem + "_mask" + out_overlay_path.suffix)
        cv2.imwrite(str(mask_sibling), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    overlay = ((1-args.alpha)*rgb.astype(np.float32) + args.alpha*color.astype(np.float32)).astype(np.uint8)
    cv2.imwrite(str(Path(args.out_overlay)), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    with open(args.out_json,"w",encoding="utf-8") as f:
        json.dump(
            {
                "image": str(Path(args.image).resolve()),
                "segments": segments
            },
            f,
            indent=2
        )

    print(f"Done. Segments: {len(segments)}")
    print(f"Saved overlay → {args.out_overlay}")
    print(f"Saved JSON    → {args.out_json}")

if __name__ == "__main__":
    main()
