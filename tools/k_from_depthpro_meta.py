#!/usr/bin/env python3
"""
k_from_depthpro_meta.py

Create a K.json compatible with the manual web alignment tool.

Behavior:
- If DepthPro meta provides f_px (focal length in pixels), use it.
- If f_px is missing/null, fall back to HFOV-based intrinsics.

Outputs:
- By default writes one K.json (either from f_px or from HFOV fallback).
- Optionally can write multiple HFOV candidates into a folder.

Usage:
  # Best case: meta has f_px
  python k_from_depthpro_meta.py --depthpro-meta meta.json --image img.png --out K.json

  # Fallback: meta has no f_px → use HFOV 60
  python k_from_depthpro_meta.py --depthpro-meta meta.json --image img.png --out K.json --hfov 60

  # Write multiple candidates (45/60/75) into a folder:
  python k_from_depthpro_meta.py --depthpro-meta meta.json --image img.png --out-dir K_candidates --hfov-list 45 60 75
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional, Tuple


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _read_image_size(image_path: Path) -> Tuple[int, int]:
    # Use OpenCV if available, else PIL.
    try:
        import cv2  # type: ignore
        im = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"cv2.imread failed for {image_path}")
        h, w = im.shape[:2]
        return int(w), int(h)
    except Exception:
        from PIL import Image  # type: ignore
        with Image.open(image_path) as im:
            w, h = im.size
        return int(w), int(h)


def _try_get(meta: dict, *keys: str) -> Optional[Any]:
    cur: Any = meta
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _get_f_px_or_none(meta: dict) -> Optional[float]:
    # Accepts explicit null -> returns None
    candidates = [
        ("f_px",),
        ("intrinsics", "f_px"),
        ("camera", "f_px"),
        ("focal_length_px",),
        ("intrinsics", "focal_length_px"),
        ("camera", "focal_length_px"),
        ("focal_px",),
        ("intrinsics", "focal_px"),
    ]
    for path in candidates:
        v = _try_get(meta, *path)
        if v is None:
            continue
        try:
            f = float(v)
            if f > 0:
                return f
        except Exception:
            continue
    return None


def K_from_fpx(W: int, H: int, f_px: float) -> dict:
    return {
        "fx": float(f_px),
        "fy": float(f_px),
        "cx": W / 2.0,
        "cy": H / 2.0,
        "width": int(W),
        "height": int(H),
        "source": "DepthPro meta f_px",
        "estimated": False,
    }


def K_from_hfov(W: int, H: int, hfov_deg: float) -> dict:
    hfov = math.radians(hfov_deg)
    fx = fy = (W / 2.0) / math.tan(hfov / 2.0)
    return {
        "fx": float(fx),
        "fy": float(fy),
        "cx": W / 2.0,
        "cy": H / 2.0,
        "width": int(W),
        "height": int(H),
        "source": f"HFOV fallback {hfov_deg} deg",
        "estimated": True,
        "hfov_deg": float(hfov_deg),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depthpro-meta", required=True)
    ap.add_argument("--image", required=True, help="RGB image used for depth (for width/height)")
    ap.add_argument("--out", default="K.json", help="Single-output K.json path")
    ap.add_argument("--hfov", type=float, default=60.0, help="HFOV used if f_px missing (default 60)")
    ap.add_argument("--out-dir", default="", help="If set, write multiple candidates here instead of --out")
    ap.add_argument("--hfov-list", type=float, nargs="*", default=[], help="HFOV candidates to write to --out-dir (e.g. 45 60 75)")
    args = ap.parse_args()

    meta = _read_json(Path(args.depthpro_meta))
    W, H = _read_image_size(Path(args.image))

    f_px = _get_f_px_or_none(meta)

    # If user requested candidates, write them
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        hfovs = args.hfov_list if args.hfov_list else [45.0, 60.0, 75.0]

        # If we actually have f_px, also write that as a candidate
        if f_px is not None:
            k = K_from_fpx(W, H, f_px)
            p = out_dir / "K_from_fpx.json"
            p.write_text(json.dumps(k, indent=2), encoding="utf-8")
            print(f"[OK] Wrote {p}")

        for h in hfovs:
            k = K_from_hfov(W, H, h)
            p = out_dir / f"K_hfov_{int(h)}.json"
            p.write_text(json.dumps(k, indent=2), encoding="utf-8")
            print(f"[OK] Wrote {p}")

        return

    # Otherwise write a single K.json
    if f_px is not None:
        K = K_from_fpx(W, H, f_px)
    else:
        K = K_from_hfov(W, H, args.hfov)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(K, indent=2), encoding="utf-8")

    if f_px is None:
        print(f"[WARN] meta has no f_px (it was null/missing). Using HFOV fallback={args.hfov} deg.")
    print(f"[OK] Wrote {out_path}")
    print(json.dumps(K, indent=2))


if __name__ == "__main__":
    main()
