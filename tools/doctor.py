#!/usr/bin/env python3
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

from config_loader import load_config


def check_import(name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(name)
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    print(f"[doctor] repo = {repo}")

    # -----------------------------
    # Config
    # -----------------------------
    try:
        cfg = load_config(repo)
    except Exception as e:
        print(f"[FAIL] config load: {type(e).__name__}: {e}")
        return 2

    print("[OK] config loaded")
    print(json.dumps(cfg, indent=2)[:600] + ("..." if len(json.dumps(cfg)) > 600 else ""))

    # -----------------------------
    # Core imports
    # -----------------------------
    must_import = [
        "numpy",
        "cv2",
        "PIL",
        "tqdm",
        "requests",
        "scipy",
        "skimage",
        "fastapi",
        "uvicorn",
        "multipart",  # python-multipart
        "transformers",
        "torch",
    ]

    failed = False
    for mod in must_import:
        ok, err = check_import(mod)
        if ok:
            print(f"[OK] import {mod}")
        else:
            print(f"[FAIL] import {mod} -> {err}")
            failed = True

    if failed:
        print("\nSome imports failed. Fix by installing missing packages:")
        print("  pip install -r requirements.txt")
        print("and ensure torch is installed for your CPU/GPU choice.")
        return 3

    # -----------------------------
    # Torch device sanity
    # -----------------------------
    import torch  # noqa

    want = (cfg.get("device") or "cpu").lower()
    has_cuda = torch.cuda.is_available()
    print(f"[info] torch cuda available = {has_cuda}")

    if want == "cuda" and not has_cuda:
        print("[WARN] config requests CUDA but torch reports no GPU/CUDA.")
        print("       Either set device=cpu in config/local.json, or reinstall torch with CUDA.")
    else:
        print(f"[OK] device selection looks compatible (device={want}).")

    # -----------------------------
    # SAM checkpoint existence
    # -----------------------------
    sam_ckpt = cfg.get("sam", {}).get("checkpoint", "models/sam/sam_vit_h_4b8939.pth")
    sam_path = (repo / sam_ckpt).resolve() if not Path(sam_ckpt).is_absolute() else Path(sam_ckpt)
    if sam_path.exists():
        print(f"[OK] SAM checkpoint found: {sam_path}")
    else:
        print(f"[FAIL] SAM checkpoint missing: {sam_path}")
        print("      Put your .pth at that path, or change config/local.json -> sam.checkpoint")
        return 4

    # -----------------------------
    # Segment Anything import
    # -----------------------------
    ok, err = check_import("segment_anything")
    if ok:
        print("[OK] import segment_anything")
    else:
        print(f"[FAIL] import segment_anything -> {err}")
        print("Fix:")
        print("  pip install git+https://github.com/facebookresearch/segment-anything.git")
        return 5

    # -----------------------------
    # click_tool checks
    # -----------------------------
    click_dir = cfg.get("review_ui", {}).get("click_tool_dir", "click_tool")
    click_dir = (repo / click_dir).resolve()
    server_py = click_dir / "server.py"
    index_html = click_dir / "index.html"

    if server_py.exists() and index_html.exists():
        print(f"[OK] click_tool files present: {click_dir}")
    else:
        print(f"[FAIL] click_tool missing expected files in: {click_dir}")
        print(f"      Need: {server_py} and {index_html}")
        return 6

    # Quick import test for click_tool server module (without running it)
    sys.path.insert(0, str(click_dir))
    try:
        import server as click_server  # type: ignore
        _ = getattr(click_server, "app", None)
        print("[OK] click_tool server imports and defines app")
    except Exception as e:
        print(f"[FAIL] click_tool server import -> {type(e).__name__}: {e}")
        print("Common fix: ensure python-multipart is installed if using UploadFile/Form.")
        return 7

    print("\n[doctor] All essential checks passed.")
    print("Next:")
    print("  1) Start click tool:  uvicorn server:app --reload --host 127.0.0.1 --port 8000")
    print("  2) Run pipeline:      python main_user.py --image <path> --review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
