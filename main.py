#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# main_user_room.py
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import subprocess
import sys
import shutil
from datetime import datetime
from pathlib import Path
import hashlib
import json
from typing import Any, Dict, Tuple, Optional, List
import time
import webbrowser
import urllib.parse
import os
import logging

import cv2
import numpy as np

from object_removal.prep_for_3d import process_image
from object_removal.run_comfy_workflow import run_comfy_workflow
from object_removal.run_gemini_inpaint import run_gemini_inpaint

from tools.config_loader import load_config
from room_placement.room_pipeline import run_room_pipeline


# ---------------------------------------------------------------------
# Repo root + config
# ---------------------------------------------------------------------

# Returns the path of the parent of current file to get the root of the whole repo.
def repo_root() -> Path:
    return Path(__file__).resolve().parent


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
def setup_logging() -> Path:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    # configuring python logging. Choosing Debug for the moment to record everything. Could potentially be scaled back later.
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            # Sends to both log file and the terminal
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("[LOG] Logging to: %s", log_file)
    return log_file


# Just a small function that takes any number of arguments for logging to make things easier
def logi(*a: Any) -> None:
    logging.info(" ".join(map(str, a)))


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# File Saving / IDs
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Takes a binary hash digest and turns it into a short hexadecimal string.
def _short_hex(digest: bytes, n: int = 12) -> str:
    return digest.hex()[:n]


# Creates a hash code from file contents, ensuring the same image counts as the same run
def img_uuid_from_bytes(img_path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    # Opening the image in binary mode and reads the file in chunks 1MB at a time
    with open(img_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return _short_hex(h.digest(), n)


# Creates a stable ID for the config dictionary
def cfg_uuid_from_json(cfg: Dict[str, Any], n: int = 12) -> str:
    # Just checking as not everything may be JSON-serialisable.
    def _normalise(x: Any) -> Any:
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, dict):
            return {k: _normalise(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_normalise(v) for v in x]
        return x

    canonical = json.dumps(_normalise(cfg), sort_keys=True, separators=(",", ":")).encode("utf-8")
    h = hashlib.sha256(canonical)
    return _short_hex(h.digest(), n)


# Creates the run folder using a unique name taken from the image ID and config ID
def make_run_root(base_runs: Path, img_path: Path, cfg: Dict[str, Any], *, suffix: str = "") -> Tuple[Path, str, str]:
    img_id = img_uuid_from_bytes(img_path)
    cfg_id = cfg_uuid_from_json(cfg)
    parts = [f"{img_id}__{cfg_id}"]
    if suffix:
        parts.append(suffix)
    run_root = base_runs / "__".join(parts)
    run_root.mkdir(parents=True, exist_ok=True)
    return run_root, img_id, cfg_id


# Helper used to save a dictionary as a JSON file
def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


# Reads a JSON file back into a Python dictionary
def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Image Handling
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def prepare_working_image(src_path: Path, dst_path: Path, max_side: int = 2048):
    img = cv2.imread(str(src_path))
    if img is None:
        raise RuntimeError(f"[INPUT] Could not read image: {src_path}")

    h, w = img.shape[:2]
    longest = max(w, h)

    resized = False
    scale = 1.0

    if longest > max_side:
        scale = max_side / float(longest)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        resized = True

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), img)

    meta = {
        "original_width": w,
        "original_height": h,
        "working_width": img.shape[1],
        "working_height": img.shape[0],
        "scale": scale,
        "resized": resized
    }

    return dst_path, meta


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Progress / Resume helpers
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _progress_path(run_root: Path) -> Path:
    return run_root / "progress.json"


def load_progress(run_root: Path) -> Optional[Dict[str, Any]]:
    p = _progress_path(run_root)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        logi(f"[RESUME] Failed to parse progress.json: {repr(e)}")
        return None


def save_progress(run_root: Path, data: Dict[str, Any]) -> None:
    write_json(_progress_path(run_root), data)


def mark_status(run_root: Path, status: str, reason: str, **extra: Any) -> None:
    prog = load_progress(run_root) or {}
    prog.update({"status": status, "reason": reason})
    prog.update(extra)
    save_progress(run_root, prog)
    
def delete_outputs_from_step(
    run_root: Path,
    base_stem: str,
    from_step: int,
    max_iters: int = 25,
) -> None:
    """
    Delete outputs for from_step and all later steps so they can be rebuilt cleanly.
    Earlier steps are preserved.
    """
    folders_to_clean = [
        run_root / "input",
        run_root / "depth_maps" / "images",
        run_root / "depth_maps" / "depth_data",
        run_root / "panoptic_segmentation" / "overlays",
        run_root / "panoptic_segmentation" / "JSONs",
        run_root / "foreground" / "masks",
        run_root / "foreground" / "overlays",
        run_root / "cutting" / "object_pngs",
        run_root / "cutting" / "background_pngs",
        run_root / "final_masks",
    ]

    for step in range(from_step, max_iters + 1):
        step_stem = _step_stem(base_stem, step)

        # Clean files matching step_stem pattern
        for folder in folders_to_clean:
            if not folder.exists():
                continue

            for p in folder.glob(f"{step_stem}*"):
                try:
                    p.unlink()
                    logi(f"[CLEAN] Deleted file: {p}")
                except Exception as e:
                    logi(f"[CLEAN] Could not delete file {p}: {repr(e)}")

        # Delete entire directories for review, manual, and inpainted
        for d in [
            run_root / "review" / f"s{step:02d}",
            run_root / "manual" / f"s{step:02d}",
            run_root / "inpainted" / f"s{step:02d}",
        ]:
            if d.exists():
                try:
                    shutil.rmtree(d)
                    logi(f"[CLEAN] Deleted directory: {d}")
                except Exception as e:
                    logi(f"[CLEAN] Could not delete directory {d}: {repr(e)}")


    
def overwrite_progress_for_step(
    run_root: Path,
    step_to_resume: int,
    current_image: Path,
    prev_mask_path: Optional[Path],
    base_stem: str,
) -> None:
    save_progress(run_root, {
        "status": "running",
        "reason": "manual_rewind",
        "base_stem": base_stem,
        "last_completed_step": step_to_resume - 1,
        "current_image": str(current_image),
        "prev_mask_path": str(prev_mask_path) if prev_mask_path else "",
    })
    logi(f"[RESUME] Rewound progress so pipeline resumes at step {step_to_resume}")



# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Review bundle helpers
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _write_overlay_preview(image_path: Path, mask_path: Path, out_png: Path, alpha: float = 0.45) -> None:
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img_bgr is None or msk is None:
        return

    red = np.zeros_like(img_bgr)
    red[:, :, 2] = 255
    m = (msk > 127)

    out = img_bgr.copy()
    out[m] = (alpha * red[m] + (1 - alpha) * out[m]).astype(np.uint8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)


def _mask_area(mask_path: Path) -> int:
    if not mask_path.exists():
        return 0
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return 0
    return int((m > 127).sum())


def _step_stem(base_stem: str, step_idx: int) -> str:
    return f"{base_stem}_s{step_idx:02d}"


def _find_inpaint_output(run_root: Path, base_stem: str, step_idx: int) -> Optional[Path]:
    step_st = _step_stem(base_stem, step_idx)
    step_dir = run_root / "inpainted" / f"s{step_idx:02d}"
    if not step_dir.exists():
        return None

    cand = step_dir / f"{step_st}_gemini.png"
    if cand.exists():
        return cand

    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        hits = sorted(step_dir.glob(f"*{ext}"))
        if hits:
            return hits[0]
    return None


# Building of this steps url for the click tool, for use in reopening the url if it is accidently closed.
def _build_review_url(run_root: Path, step: int, ui_url: str) -> str:
    params = {"run_root": str(run_root), "step": str(step)}
    return ui_url.rstrip("/") + "/?" + urllib.parse.urlencode(params)


def _open_review_ui(run_root: Path, step: int, ui_url: str) -> None:
    url = _build_review_url(run_root, step, ui_url)
    logi(f"[REVIEW] Opening UI: {url}")
    try:
        webbrowser.open(url, new=1, autoraise=True)
    except Exception as e:
        logi(f"[REVIEW] Could not auto-open browser: {repr(e)}")


def _wait_for_user_decision(run_root: Path, step: int, ui_url: str) -> Tuple[str, Optional[Path]]:
    manual_dir = run_root / "manual" / f"s{step:02d}"
    selected_mask = manual_dir / "selected_mask.png"
    user_done = manual_dir / "USER_DONE.json"

    url = _build_review_url(run_root, step, ui_url)

    logi(f"[REVIEW] Waiting for user decision in: {manual_dir}")
    logi("         - Save selection => selected_mask.png")
    logi("         - No more objects => USER_DONE.json")
    logi(f"[REVIEW] If browser is accidently closed, please reopen at: {url}")
    while True:
        if user_done.exists():
            logi("[REVIEW] User indicated: no more objects.")
            return "done", None
        if selected_mask.exists():
            logi(f"[REVIEW] Found selected mask: {selected_mask}")
            return "mask", selected_mask
        time.sleep(0.4)
        


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Meshy helpers
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _find_meshy_images(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if not folder.exists():
        return []
    return sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and p.stem.lower().endswith("_3dsrc")
    ])


def _confirm_meshy(images: List[Path], folder: Path) -> bool:
    print("\n" + "=" * 70)
    print("[MESHY] Ready to submit images for 3D generation")
    print(f"[MESHY] Folder: {folder}")
    print(f"[MESHY] Count: {len(images)}")

    show = images[:30]
    for i, p in enumerate(show, 1):
        print(f" {i:02d}) {p.name}")
    if len(images) > len(show):
        print(f"  ... and {len(images) - len(show)} more")

    print("-" * 70)
    print("If you want to exclude anything, delete it from that folder now,")
    print("then answer 'y' to proceed (or 'n' to skip).")
    print("=" * 70)

    while True:
        ans = input("[MESHY] Proceed and submit these images to Meshy for conversion to 3D (y/n): ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please type 'y' or 'n'.")


def _get_meshy_api_key(cfg: Dict[str, Any]) -> str:
    key = os.environ.get("MESHY_API_KEY", "").strip()
    if key:
        return key

    key = (cfg.get("meshy", {}) or {}).get("api_key", "")
    key = str(key).strip()
    if key:
        return key

    raise RuntimeError("MESHY_API_KEY is not set. Set it in your terminal before running.")


def _run_meshy(images: List[Path], run_root: Path, meshy_script: Path, cfg: Dict[str, Any]) -> None:
    if not meshy_script.exists():
        raise FileNotFoundError(f"Meshy script not found: {meshy_script}")

    api_key = _get_meshy_api_key(cfg)

    meshy_out_dir = run_root / "meshy"
    meshy_out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(meshy_script),
        *[str(p) for p in images],
        "--out-dir", str(meshy_out_dir),
        "--api-key", api_key,
        "--format", "glb",
        "--enable-pbr",
    ]

    env = os.environ.copy()
    env["MESHY_API_KEY"] = api_key

    logging.info("[MESHY] Running: %s", " ".join(cmd[:8] + ["..."] if len(cmd) > 8 else cmd))
    subprocess.run(cmd, check=True, env=env)
    logging.info("[MESHY] Done. Outputs in: %s", meshy_out_dir)


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# GLB discovery
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _find_meshy_manifest(meshy_out_dir: Path) -> Optional[Path]:
    p = meshy_out_dir / "meshy_manifest.json"
    return p if p.exists() else None


def _extract_success_glbs(meshy_manifest: Dict[str, Any]) -> List[Path]:
    items = meshy_manifest.get("items", [])
    glbs: List[Path] = []
    for it in items:
        f = it.get("file", "")
        if not f:
            continue
        fp = Path(f)
        if fp.suffix.lower() == ".glb" and fp.exists():
            glbs.append(fp)
    return glbs


def get_meshy_glbs(run_root: Path) -> List[Path]:
    meshy_out_dir = run_root / "meshy"
    manifest_path = _find_meshy_manifest(meshy_out_dir)

    glbs: List[Path] = []
    if manifest_path:
        try:
            man = _read_json(manifest_path)
            glbs = _extract_success_glbs(man)
        except Exception:
            logging.exception("[GLB] Failed reading/parsing: %s", manifest_path)

    if not glbs and meshy_out_dir.exists():
        glbs = sorted(meshy_out_dir.glob("*.glb"))

    return glbs


def _infer_step_stem_from_glb(glb_path: Path) -> Optional[str]:
    name = glb_path.stem
    base = name.rsplit("_", 1)[0]
    base = base.replace("_object_3dsrc", "")
    base = base.replace("_3dsrc", "")
    return base or None


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Blender localisation pipeline call
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _run_full_blender_pipeline_for_glb(
    *,
    blender_pipeline_script: Path,
    blender_exe: Path,
    model_name: str,
    glb_path: Path,
    scene_image: Path,
    scene_mask: Path,
    run_root: Path,
) -> None:
    if not blender_pipeline_script.exists():
        raise FileNotFoundError(f"Blender pipeline script not found: {blender_pipeline_script}")
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB not found: {glb_path}")
    if not scene_image.exists():
        raise FileNotFoundError(f"Scene image not found: {scene_image}")
    if not scene_mask.exists():
        raise FileNotFoundError(f"Scene mask not found: {scene_mask}")

    cmd = [
        sys.executable,
        str(blender_pipeline_script),
        model_name,
        str(glb_path),
        str(scene_image),
        str(scene_mask),
        "--run-root", str(run_root),
        "--blender-exe", str(blender_exe),
        "--num-views", "36",
        "--depthpro-device", "cuda",
        "--depthpro-fp16",
        "--sim3-thresh-m", "0.15",
        "--sim3-iters", "5000",
    ]
    logging.info("[BLENDER_PIPE] Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Object placement
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _run_place_object_from_pose_packet(
    *,
    blender_exe: Path,
    placement_script: Path,
    mesh_glb: Path,
    pose_packet: Path,
    out_blend: Path,
    scene_image: Optional[Path] = None,
    in_blend: Optional[Path] = None,
    collection: str = "PlacedObjects",
    mesh_base_scale: float = 1.0,
    scale_mult: float = 1.0,
    prefer: str = "sim3",
    reuse_camera: bool = True,
    set_intrinsics: bool = False,
    force_camera_identity: bool = False,
) -> None:
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")
    if not placement_script.exists():
        raise FileNotFoundError(f"Placement script not found: {placement_script}")
    if not mesh_glb.exists():
        raise FileNotFoundError(f"Mesh GLB not found: {mesh_glb}")
    if not pose_packet.exists():
        raise FileNotFoundError(f"pose_packet.json not found: {pose_packet}")

    cmd = [
        str(blender_exe),
        "-b",
        "--python", str(placement_script),
        "--",
        "--mesh", str(mesh_glb),
        "--pose", str(pose_packet),
        "--out-blend", str(out_blend),
        "--collection", str(collection),
        "--mesh-base-scale", str(float(mesh_base_scale)),
        "--scale-mult", str(float(scale_mult)),
        "--prefer", str(prefer),
    ]

    if scene_image is not None:
        cmd += ["--scene-image", str(scene_image)]
    if in_blend is not None:
        cmd += ["--in-blend", str(in_blend)]

    if reuse_camera:
        cmd += ["--reuse-camera"]
    else:
        cmd += ["--no-reuse-camera"]

    cmd += ["--set-intrinsics" if set_intrinsics else "--no-set-intrinsics"]

    if force_camera_identity:
        cmd += ["--force-camera-identity"]

    logging.info("[PLACE] Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _run_blender_postprocess_upright_flat(
    *,
    blender_exe: Path,
    blend_path: Path,
    postprocess_script: Path,
    collection: str,
    max_dim: float = 0.35,
    bottom_band_frac: float = 0.02,
    twist_deg: float = 0.0,
    target_max_dim: float = 0.0,
    rescale_only_if_smaller: bool = True,
) -> None:
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend not found: {blend_path}")
    if not postprocess_script.exists():
        raise FileNotFoundError(f"Postprocess script not found: {postprocess_script}")

    cmd = [
        str(blender_exe),
        "-b",
        str(blend_path),
        "--python",
        str(postprocess_script),
        "--",
        "--collection", collection,
        "--max-dim", str(max_dim),
        "--bottom-band-frac", str(bottom_band_frac),
        "--twist-deg", str(twist_deg),
    ]

    if target_max_dim and target_max_dim > 0:
        cmd += ["--target-max-dim", str(target_max_dim)]
        if rescale_only_if_smaller:
            cmd += ["--rescale-only-if-smaller"]
        cmd += ["--save"]

    logging.info("[POST] Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Marble + Empty room
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _confirm_marble(image: Path) -> bool:
    print("\n" + "=" * 70)
    print("[ROOM] Room generation step (Gemini + Marble)")
    print(f"[ROOM] Source image: {image}")
    print()
    print("Options:")
    print("  y = Generate a NEW room using Gemini + Marble")
    print("  n = Skip generation")
    print("      → If a room_collider.glb already exists, it will be reused.")
    print("      → A room mesh can be produced using the Marble UI and placed into <run_id>\Room.")
    print("      → If no room exists, the align stage will be skipped")
    print("=" * 70)

    while True:
        ans = input("[ROOM] Proceed (y/n): ").strip().lower()

        if ans in ("y", "yes"):
            return True

        if ans in ("n", "no"):
            return False

        print("[ROOM] Please type 'y' or 'n'.")

def _run_empty_room_gemini_full(
    *,
    original_image: Path,
    run_root: Path,
    cfg: Dict[str, Any],
) -> Tuple[Optional[Path], Optional[Path]]:
    ecfg = cfg.get("empty_room", {}) or {}
    if not ecfg.get("enabled", False):
        logging.info("[ROOM] empty_room.enabled is false, skipping")
        return None, None

    try:
        from tools.run_gemini_empty_room_full import run_gemini_empty_and_bounded_room
    except Exception:
        raise RuntimeError("Could not import tools.run_gemini_empty_room_full_and_bounded")

    out_dir = run_root / "Room"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_empty = out_dir / "empty_room.png"
    out_bounded = out_dir / "bounded_room.png"

    model = str(ecfg.get("model", "gemini-3-pro-image-preview"))
    #api_key_env = str(ecfg.get("api_key_env", "GEMINI_API_KEY"))
    api_key_env = str(
        ecfg.get(
            "api_key_env",
            cfg.get("inpaint", {}).get("gemini_api_key_env", "GEMINI_API_KEY")
        )
    )
    extra_empty = str(ecfg.get("extra_empty", ecfg.get("extra", "")))
    extra_bounded = str(ecfg.get("extra_bounded", ""))

    logging.info("[ROOM] Generating empty room + bounded room via Gemini API calls")

    empty_out, bounded_out = run_gemini_empty_and_bounded_room(
        original_image=original_image,
        model=model,
        api_key_env=api_key_env,
        out_empty_path=out_empty,
        out_bounded_path=out_bounded,
        extra_empty_instructions=extra_empty,
        extra_bounded_instructions=extra_bounded,
    )

    if empty_out is None or not Path(empty_out).exists():
        logging.warning("[ROOM] Gemini empty-room generation failed or returned no file")
        empty_out = None
    else:
        logging.info("[ROOM] Saved empty room: %s", empty_out)

    if bounded_out is None or not Path(bounded_out).exists():
        logging.warning("[ROOM] Gemini bounded-room generation failed or returned no file")
        bounded_out = None
    else:
        logging.info("[ROOM] Saved bounded room: %s", bounded_out)

    return empty_out, bounded_out


def _run_marble_room_from_images(
    *,
    room_images: List[Path],
    run_root: Path,
    cfg: Dict[str, Any],
) -> Optional[Path]:
    mcfg = cfg.get("marble_room", {}) or {}
    if not mcfg.get("enabled", False):
        logging.info("[ROOM] marble_room.enabled is false, skipping")
        return None

    script = (repo_root() / "room_placement" / "marble" / "marble_room_from_image.py").resolve()
    if not script.exists():
        raise FileNotFoundError(f"Marble room script not found: {script}")

    out_dir = run_root / "Room"
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_images = [Path(p) for p in room_images if p is not None and Path(p).exists()]
    if not valid_images:
        logging.info("[ROOM] No valid room images supplied to Marble")
        return None

    api_key_env_name = str(mcfg.get("api_key_env", "WLT_API_KEY")).strip()
    api_key_value = os.environ.get(api_key_env_name, "").strip()

    if not api_key_value:
        api_key_value = str(mcfg.get("api_key", "")).strip()

    if not api_key_value:
        raise RuntimeError(
            f"[ROOM] No Marble API key found. Set env var '{api_key_env_name}' "
            f"or add marble_room.api_key to local.json"
        )

    cmd = [
        sys.executable,
        str(script),
        "--out-dir", str(out_dir),
        "--api-key-env", api_key_env_name,
        "--model", str(mcfg.get("model", "Marble 0.1-plus")),
        "--text-prompt", str(mcfg.get("text_prompt", "a compact indoor room with visible back wall and enclosed structure")),
    ]

    for img in valid_images:
        cmd += ["--image", str(img)]

    if bool(mcfg.get("is_pano", False)):
        cmd += ["--is-pano"]

    env = os.environ.copy()
    env[api_key_env_name] = api_key_value

    logging.info("[ROOM] Running %s", " ".join(cmd))
    logging.info("[ROOM] Using Marble env name: %s", api_key_env_name)
    logging.info("[ROOM] Marble key present: %s", bool(api_key_value))

    subprocess.run(cmd, check=True, env=env)

    collider_glb = out_dir / "room_collider.glb"
    if not collider_glb.exists():
        raise FileNotFoundError(f"[ROOM] Expected collider GLB missing: {collider_glb}")

    logging.info("[ROOM] Room collider GLB: %s", collider_glb)
    return collider_glb


def _find_existing_room_collider(*, runs_root: Path, run_root: Path, img_id: str) -> Optional[Path]:
    here = run_root / "Room" / "room_collider.glb"
    if here.exists():
        logging.info("[ROOM] Reusing existing collider in this run: %s", here)
        return here

    pattern = f"{img_id}__*__inpaint"
    candidates = []
    for d in runs_root.glob(pattern):
        p = d / "Room" / "room_collider.glb"
        if p.exists():
            try:
                candidates.append((p.stat().st_mtime, p))
            except Exception:
                candidates.append((0.0, p))

    if not candidates:
        return None

    candidates.sort(key=lambda t: t[0], reverse=True)
    best = candidates[0][1]
    logging.info("[ROOM] Reusing collider from previous run: %s", best)
    return best


def _copy_collider_into_current_run(src_glb: Path, run_root: Path) -> Path:
    out_dir = run_root / "Room"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = (out_dir / "room_collider.glb").resolve()
    src = Path(src_glb).resolve()

    if src == dst:
        logging.info("[ROOM] Collider already in current run. No copy needed: %s", dst)
        return dst

    shutil.copy(src, dst)
    logging.info("[ROOM] Copied collider into current run: %s", dst)
    return dst


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# CLI args + pipeline cfg
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
DEFAULT_PANOPTIC = {"min_area": 400, "alpha": 0.55}
DEFAULT_NEAREST = {
    "things_only": True,
    "min_area_pixels": 300,
    "max_area_ratio": 0.25,
    "border_margin": 6,
    "min_depth_quantile": 0.70,
    "edge_weight": 0.15,
}
DEFAULT_CUTTING = {"feather": 4}

DEFAULT_GEMINI_PROMPT = (
    "You are editing an indoor real-estate photo. "
    "The image contains an empty or transparent region where an object was removed. "
    "Fill ONLY that region so it perfectly continues the surrounding sofa fabric, wall, rug, "
    "and table surface. "
    "Do NOT add any new objects, sculptures, decorations, text, or shapes in that area. "
    "The goal is that it looks like the original object was never there."
)


def build_arg_parser(cfg: Dict[str, Any]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Iterative object removal pipeline (interactive review)")

    parser.add_argument("--image", required=True, help="Path to the input image")

    parser.add_argument(
        "--sam-checkpoint",
        default=cfg.get("sam", {}).get("checkpoint", ""),
        help="Path to SAM checkpoint (default from config)",
    )
    parser.add_argument(
        "--sam-model-type",
        choices=["vit_h", "vit_l", "vit_b"],
        default=cfg.get("sam", {}).get("model_type", "vit_h"),
    )
    parser.add_argument("--device", default=cfg.get("device", "auto"), help="cuda/cpu/auto")

    parser.add_argument(
        "--ui-url",
        default=cfg.get("review_ui", {}).get("url", "http://127.0.0.1:8000"),
        help="URL where your FastAPI UI is hosted",
    )

    review_group = parser.add_mutually_exclusive_group()
    review_group.add_argument(
        "--review",
        dest="review_mode",
        action="store_const",
        const="always",
        help="Open the UI at EVERY step (force manual review).",
    )
    review_group.add_argument(
        "--no-review",
        dest="review_mode",
        action="store_const",
        const="never",
        help="Never open UI (pure automatic).",
    )
    parser.set_defaults(review_mode="auto")

    parser.add_argument(
        "--inpaint-backend",
        choices=["gemini", "comfy"],
        default=cfg.get("inpaint", {}).get("backend", "gemini"),
        help="Inpainting backend",
    )
    parser.add_argument(
        "--gemini-key-env",
        default=cfg.get("inpaint", {}).get("gemini_api_key_env", "GEMINI_API_KEY"),
        help="Environment variable name containing Gemini API key",
    )

    parser.add_argument(
        "--comfy-workflow",
        default=cfg.get("comfy", {}).get("workflow_json", ""),
        help="Path to ComfyUI workflow json (only needed if using comfy backend)",
    )

    parser.add_argument(
        "--comfy-url",
        default=cfg.get("comfy", {}).get("url", "http://127.0.0.1:8188"),
        help="ComfyUI server URL",
    )
    parser.add_argument("--comfy-image-node-id", default=str(cfg.get("comfy", {}).get("image_node_id", "13")))
    parser.add_argument("--comfy-mask-node-id", default=str(cfg.get("comfy", {}).get("mask_node_id", "11")))
    
    parser.add_argument(
        "--comfy-output-dir",
        default=cfg.get("comfy", {}).get("output_dir", ""),
        help="Path to ComfyUI output directory (only needed if using comfy backend)",
    )

    parser.add_argument("--run-meshy", dest="run_meshy", action="store_true", help="Submit *_3dsrc images to Meshy")
    parser.add_argument("--skip-meshy", dest="run_meshy", action="store_false", help="Skip Meshy submission")
    parser.set_defaults(run_meshy=True)

    parser.add_argument("--run-blender", dest="run_blender", action="store_true", help="Run Blender pipeline after Meshy")
    parser.add_argument("--skip-blender", dest="run_blender", action="store_false", help="Skip Blender pipeline")
    parser.set_defaults(run_blender=True)

    parser.add_argument(
        "--skip-marble",
        action="store_true",
        help="Skip Marble generation (will still reuse an existing room_collider.glb if found).",
    )

    parser.add_argument(
        "--from-step",
        type=int,
        default=0,
        help="Restart from this step number within the same run folder (same image+config). Example: --from-step 2",
    )

    return parser


def build_pipeline_cfg(cfg: Dict[str, Any], args: argparse.Namespace, sam_ckpt_path: Path) -> Dict[str, Any]:
    pipeline_cfg = {
        "sam_checkpoint": str(sam_ckpt_path),
        "sam_model_type": args.sam_model_type,
        "device": args.device,
        "midas_model": cfg.get("depth", {}).get("model_name", "DA3_LARGE"),
        "panoptic": cfg.get("panoptic", DEFAULT_PANOPTIC),
        "nearest_object": cfg.get("nearest_object", DEFAULT_NEAREST),
        "cutting": cfg.get("cutting", DEFAULT_CUTTING),
        "inpaint_backend": args.inpaint_backend,
        "gemini": {
            "model": cfg.get("gemini", {}).get("model", "gemini-3-pro-image-preview"),
            "api_key_env": args.gemini_key_env,
            "prompt": cfg.get("gemini", {}).get("prompt", DEFAULT_GEMINI_PROMPT),
        },
        "comfy": {
            "workflow_json": str(Path(args.comfy_workflow).expanduser()),
            "url": args.comfy_url,
            "image_node_id": str(args.comfy_image_node_id),
            "mask_node_id": str(args.comfy_mask_node_id),
            "output_dir": str(Path(args.comfy_output_dir).expanduser()),
        },
        "review_mode": str(args.review_mode),
        "ui_url": args.ui_url,
    }
    return pipeline_cfg


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 1: Iterative inpaint loop
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_iterative_inpaint(
    *,
    run_root: Path,
    image_path: Path,
    pipeline_cfg: Dict[str, Any],
    args: argparse.Namespace,
    script_paths: Dict[str, Path],
    from_step: int,
) -> Tuple[str, Optional[Path]]:
    MAX_ITERS = 25
    MIN_MASK_AREA = 500

    base_stem = image_path.stem

    input_dir = run_root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    out_root = run_root

    depth_root = out_root / "depth_maps"
    output_dir = depth_root
    output_dir_image = depth_root / "images"
    output_dir_data = depth_root / "depth_data"

    pano_root = out_root / "panoptic_segmentation"
    pano_overlays = pano_root / "overlays"
    pano_jsons = pano_root / "JSONs"

    fg_root = out_root / "foreground"
    fg_masks_dir = fg_root / "masks"
    fg_ovl_dir = fg_root / "overlays"

    cut_root = out_root / "cutting"
    cut_object_dir = cut_root / "object_pngs"
    cut_background_dir = cut_root / "background_pngs"

    for d in [
        output_dir,
        output_dir_image,
        output_dir_data,
        pano_overlays,
        pano_jsons,
        fg_masks_dir,
        fg_ovl_dir,
        cut_object_dir,
        cut_background_dir,
        (out_root / "inpainted"),
    ]:
        d.mkdir(parents=True, exist_ok=True)

    if image_path.is_file():
        input_copy = input_dir / image_path.name
        shutil.copy(image_path, input_copy)
        logi(f"[INPUT] Copied {image_path.name} -> {input_dir}")

        working_image_path, resize_meta = prepare_working_image(
            image_path,
            input_copy,
            max_side=2048,
        )
        logi(
            f"[INPUT] Original: {resize_meta['original_width']}x{resize_meta['original_height']} | "
            f"Working: {resize_meta['working_width']}x{resize_meta['working_height']} | "
            f"Resized: {resize_meta['resized']}"
        )

        image_path = working_image_path
    else:
        raise FileNotFoundError(f"Invalid path: {image_path}")

    # --------------------------------------------------------------------------
    # LOAD PROGRESS
    # --------------------------------------------------------------------------
    prog = load_progress(run_root)

    if prog and prog.get("status") in {"running", "stopped", "failed", "awaiting_review", "done"}:
        last = int(prog.get("last_completed_step", 0))
        resume_step = last + 1

        current_image = Path(prog.get("current_image", str(image_path)))
        if not current_image.exists():
            logi(f"[RESUME] current_image missing: {current_image} -> using original")
            current_image = image_path

        prev_mask_path = Path(prog["prev_mask_path"]) if prog.get("prev_mask_path") else None
        prev_mask_bin = None
        if prev_mask_path and prev_mask_path.exists():
            m = cv2.imread(str(prev_mask_path), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                prev_mask_bin = (m > 127)

        logi(f"[RESUME] Found progress.json -> resuming at step {resume_step}")
    else:
        resume_step = 1
        current_image = image_path
        prev_mask_bin = None

    # --------------------------------------------------------------------------
    # FORCED RESTART FROM A SPECIFIC STEP
    # --------------------------------------------------------------------------
    if from_step and from_step > 0:
        if from_step < 1 or from_step > MAX_ITERS:
            raise ValueError(f"--from-step must be between 1 and {MAX_ITERS}")

        resume_step = from_step

        if resume_step == 1:
            current_image = image_path
            prev_mask_bin = None
            logi("[FROM-STEP] Forced restart at step 1 using original working image.")
        else:
            prev_img = _find_inpaint_output(run_root, base_stem, resume_step - 1)
            if prev_img is None or not prev_img.exists():
                raise FileNotFoundError(
                    f"--from-step {resume_step} requested, but cannot find inpaint output for step {resume_step-1} "
                    f"under: {run_root / 'inpainted' / f's{resume_step-1:02d}'}"
                )

            current_image = prev_img

            prev_final_mask = run_root / "final_masks" / f"{_step_stem(base_stem, resume_step-1)}_mask.png"
            prev_mask_bin = None
            if prev_final_mask.exists():
                m = cv2.imread(str(prev_final_mask), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    prev_mask_bin = (m > 127)

            logi(f"[FROM-STEP] Forced restart at step {resume_step}. current_image={current_image}")

        logi(f"[FROM-STEP] Cleaning outputs from step {resume_step} onwards...")
        delete_outputs_from_step(run_root, base_stem, resume_step, MAX_ITERS)
        logi("[FROM-STEP] Cleanup complete.")

    # --------------------------------------------------------------------------
    # IF ALREADY DONE AND NOT FORCING RESTART, SKIP
    # --------------------------------------------------------------------------
    if (
        prog
        and str(prog.get("status", "")).lower() == "done"
        and not (from_step and from_step > 0)
    ):
        logi("[RESUME] progress.json says object removal is complete.")
        logi(f"[RESUME] Skipping iterative inpaint and using: {current_image}")
        return "done", current_image

    save_progress(run_root, {
        "status": "running",
        "reason": "",
        "base_stem": base_stem,
        "last_completed_step": resume_step - 1,
        "current_image": str(current_image),
        "prev_mask_path": "",
    })

    logi("=== Iterative removal begins ===")

    first_depth_npy: Optional[Path] = None
    if resume_step > 1:
        s01_stem = _step_stem(base_stem, 1)
        candidate = output_dir_data / f"{s01_stem}_depth_{pipeline_cfg['midas_model']}.npy"
        if candidate.exists():
            first_depth_npy = candidate
            logging.info("[DEPTH] Resume: found step1 depth npy: %s", first_depth_npy)

    depth_script = script_paths["depth_script"]
    panoptic_script = script_paths["panoptic_script"]
    nearest_script = script_paths["nearest_script"]
    cutting_script = script_paths["cutting_script"]
    workflow_json = script_paths["workflow_json"]

    for p, name in [
        (depth_script, "depth_script"),
        (panoptic_script, "panoptic_script"),
        (nearest_script, "nearest_script"),
        (cutting_script, "cutting_script"),
    ]:
        logi(f"{name}: {p} | exists={p.exists()}")

    final_status = "running"

    try:
        for step in range(resume_step, MAX_ITERS + 1):
            logi(f"--- Step {step} ---")
            step_stem = _step_stem(base_stem, step)

            # Always normalise the step image to a clean 3-channel PNG
            step_input = (input_dir / f"{step_stem}.png").resolve()
            norm_img = cv2.imread(str(current_image), cv2.IMREAD_COLOR)
            if norm_img is None:
                raise RuntimeError(f"[STEP] Could not read current image for step input: {current_image}")
            cv2.imwrite(str(step_input), norm_img)
            logi(f"[STEP] Prepared normalized step input: {step_input}")

            depth_cmd = [
                sys.executable, str(depth_script),
                "--input-dir", str(step_input),
                "--output-dir", str(output_dir),
                "--png-dir", str(output_dir_image),
                "--npy-dir", str(output_dir_data),
            ]
            subprocess.run(depth_cmd, check=True)

            depth_npy = output_dir_data / f"{step_stem}_depth_{pipeline_cfg['midas_model']}.npy"
            if not depth_npy.exists():
                raise FileNotFoundError(f"Expected depth file not found: {depth_npy}")

            if step == 1 and first_depth_npy is None:
                first_depth_npy = depth_npy

            panoptic_cmd = [
                sys.executable, str(panoptic_script),
                "--image", str(step_input),
                "--sam-checkpoint", pipeline_cfg["sam_checkpoint"],
                "--model-type", pipeline_cfg["sam_model_type"],
                "--out-overlay", str(pano_overlays / f"{step_stem}_overlay.png"),
                "--out-json", str(pano_jsons / f"{step_stem}.json"),
                "--device", pipeline_cfg["device"],
                "--min-area", str(pipeline_cfg["panoptic"]["min_area"]),
                "--alpha", str(pipeline_cfg["panoptic"]["alpha"]),
            ]
            subprocess.run(panoptic_cmd, check=True)

            pano_mask = pano_overlays / f"{step_stem}_overlay_mask.png"
            if not pano_mask.exists():
                alt = pano_overlays / f"{step_stem}_mask.png"
                if alt.exists():
                    pano_mask = alt

            segments_json = pano_jsons / f"{step_stem}.json"
            out_mask = fg_masks_dir / f"{step_stem}_nearest_object.png"
            out_overlay = fg_ovl_dir / f"{step_stem}_nearest_overlay.png"

            nearest_cmd = [
                sys.executable, str(nearest_script),
                "--depth-npy", str(depth_npy),
                "--panoptic-mask", str(pano_mask),
                "--segments-json", str(segments_json),
                "--image", str(step_input),
                "--out-mask", str(out_mask),
                "--out-overlay", str(out_overlay),
                "--min-area-pixels", str(pipeline_cfg["nearest_object"]["min_area_pixels"]),
                "--max-area-ratio", str(pipeline_cfg["nearest_object"]["max_area_ratio"]),
                "--border-margin", str(pipeline_cfg["nearest_object"]["border_margin"]),
                "--min-depth-quantile", str(pipeline_cfg["nearest_object"]["min_depth_quantile"]),
                "--edge-weight", str(pipeline_cfg["nearest_object"]["edge_weight"]),
                "--things-only",
                "--depth-model", "da3",
            ]

            proc = subprocess.run(nearest_cmd, text=True, capture_output=True)
            if proc.returncode != 0:
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if "No valid instance found under current rules" in combined:
                    logi("[INFO] Auto-selection found no valid instances. Sending to UI.")
                    goto_review = True
                    out_mask = None
                else:
                    print(proc.stdout)
                    print(proc.stderr)
                    raise subprocess.CalledProcessError(
                        proc.returncode,
                        nearest_cmd,
                        output=proc.stdout,
                        stderr=proc.stderr,
                    )
            else:
                goto_review = False

            if out_mask is not None:
                area = _mask_area(out_mask)
                logi(f"[MASK] Nearest-object area: {area} px")
                if area < MIN_MASK_AREA:
                    logi("[INFO] Mask too small. Sending to UI.")
                    goto_review = True

            if out_mask is not None and out_mask.exists():
                mask_img = cv2.imread(str(out_mask), cv2.IMREAD_GRAYSCALE)
                if mask_img is None:
                    goto_review = True
                else:
                    curr_mask_bin = (mask_img > 127)
                    apply_iou_guard = (prev_mask_bin is not None) and (step > 1)
                    if apply_iou_guard:
                        inter = np.logical_and(prev_mask_bin, curr_mask_bin).sum()
                        union = np.logical_or(prev_mask_bin, curr_mask_bin).sum()
                        iou = inter / max(1, union)
                        logi(f"[IOU] IoU with previous step: {iou:.3f}")
                        if iou > 0.9:
                            logi(f"[IOU] High overlap (iou={iou:.3f}). Forcing UI.")
                            goto_review = True
                    prev_mask_bin = curr_mask_bin

            review_mode = pipeline_cfg.get("review_mode", "auto").lower()
            force_ui = (review_mode == "always")
            allow_ui = (review_mode in ("always", "auto"))
            need_ui = force_ui or (goto_review is True)
            if need_ui and not allow_ui:
                need_ui = False

            if need_ui:
                review_dir = out_root / "review" / f"s{step:02d}"
                review_dir.mkdir(parents=True, exist_ok=True)

                review_image = review_dir / "step_image.png"
                shutil.copy(step_input, review_image)

                proposed_mask = review_dir / "proposed_mask.png"
                preview_png = review_dir / "preview_overlay.png"

                has_proposed = (out_mask is not None) and (out_mask.exists())
                if has_proposed:
                    shutil.copy(out_mask, proposed_mask)
                    _write_overlay_preview(review_image, proposed_mask, preview_png, alpha=0.45)
                    proposed_mask_path = str(proposed_mask)
                    preview_png_path = str(preview_png)
                else:
                    proposed_mask_path = ""
                    preview_png_path = ""

                review_request = {
                    "step": step,
                    "step_stem": step_stem,
                    "image": str(review_image),
                    "proposed_mask": proposed_mask_path,
                    "preview_overlay": preview_png_path,
                    "run_root": str(out_root),
                    "manual_out_dir": str(out_root / "manual" / f"s{step:02d}"),
                    "note": "Pick an object by clicking (or choose 'No more objects').",
                }
                write_json(review_dir / "review_request.json", review_request)

                mark_status(
                    run_root,
                    "awaiting_review",
                    f"waiting for user decision at step {step}",
                    last_completed_step=step - 1,
                    current_image=str(current_image),
                    prev_mask_path=str(out_mask) if out_mask else "",
                    step_waiting=step,
                    review_dir=str(review_dir),
                    review_request=str(review_dir / "review_request.json"),
                )

                _open_review_ui(out_root, step, pipeline_cfg.get("ui_url", "http://127.0.0.1:8000"))
                decision, selected = _wait_for_user_decision(
                    out_root,
                    step,
                    pipeline_cfg.get("ui_url", "http://127.0.0.1:8000"),
                )

                if decision == "done":
                    final_status = "done"
                    mark_status(
                        run_root,
                        "done",
                        "user confirmed no more objects",
                        last_completed_step=step - 1,
                        current_image=str(current_image),
                        prev_mask_path="",
                    )
                    break

                mask_to_use = selected
                logi(f"[MANUAL] Using mask: {mask_to_use}")

                final_masks_dir = run_root / "final_masks"
                final_masks_dir.mkdir(parents=True, exist_ok=True)
                step_final_mask = final_masks_dir / f"{step_stem}_mask.png"
                shutil.copy(mask_to_use, step_final_mask)
                logi(f"[MASK] Saved final mask: {step_final_mask}")
            else:
                if out_mask is None or not out_mask.exists():
                    final_status = "done"
                    mark_status(
                        run_root,
                        "done",
                        "no valid instance found and UI not used",
                        last_completed_step=step - 1,
                        current_image=str(current_image),
                        prev_mask_path="",
                    )
                    break
                mask_to_use = out_mask

            step_obj = cut_object_dir / f"{step_stem}_object.png"
            step_bg = cut_background_dir / f"{step_stem}_background.png"

            def _apply(img: Path, msk: Path, outp: Path, where: str) -> None:
                subprocess.run([
                    sys.executable, str(cutting_script),
                    "--image", str(img),
                    "--mask", str(msk),
                    "--out", str(outp),
                    "--transparent-where", where,
                    "--feather", str(pipeline_cfg["cutting"]["feather"]),
                ], check=True)

            _apply(step_input, mask_to_use, step_obj, "outside")
            _apply(step_input, mask_to_use, step_bg, "mask")

            inpaint_step = out_root / "inpainted" / f"s{step:02d}"
            inpaint_step.mkdir(parents=True, exist_ok=True)

            backend = pipeline_cfg.get("inpaint_backend", "comfy").lower()

            if backend == "gemini":
                gcfg = pipeline_cfg["gemini"]
                out_file = inpaint_step / f"{step_stem}_gemini.png"

                next_img = run_gemini_inpaint(
                    original_image=step_input,
                    mask_image=mask_to_use,
                    prompt=gcfg["prompt"],
                    model=gcfg["model"],
                    api_key_env=gcfg["api_key_env"],
                    out_path=out_file,
                )

                if not next_img or not next_img.exists():
                    mark_status(
                        run_root,
                        "failed",
                        "gemini inpaint failed",
                        last_completed_step=step - 1,
                        current_image=str(current_image),
                        prev_mask_path="",
                    )
                    final_status = "failed"
                    break

                current_image = next_img

            elif backend == "comfy":
                comfy_outputs = run_comfy_workflow(
                    workflow_json=workflow_json,
                    original_image=step_input,
                    background_image=step_bg,
                    comfy_url=pipeline_cfg["comfy"]["url"],
                    image_node_id=pipeline_cfg["comfy"]["image_node_id"],
                    mask_node_id=pipeline_cfg["comfy"]["mask_node_id"],
                    comfy_output_dir=Path(pipeline_cfg["comfy"]["output_dir"]),
                    save_dir=inpaint_step,
                )
                if not comfy_outputs:
                    mark_status(
                        run_root,
                        "failed",
                        "no ComfyUI outputs returned",
                        last_completed_step=step - 1,
                        current_image=str(current_image),
                        prev_mask_path="",
                    )
                    final_status = "failed"
                    break
                current_image = comfy_outputs[0]

            else:
                raise ValueError(f"Unknown inpaint_backend: {backend}")

            save_progress(run_root, {
                "status": "running",
                "reason": "",
                "base_stem": base_stem,
                "last_completed_step": step,
                "current_image": str(current_image),
                "prev_mask_path": str(mask_to_use),
            })

        else:
            final_status = "done"
            mark_status(
                run_root,
                "done",
                "completed all iterations",
                last_completed_step=MAX_ITERS,
                current_image=str(current_image),
                prev_mask_path="",
            )

    except subprocess.CalledProcessError as e:
        final_status = "failed"
        mark_status(
            run_root,
            "failed",
            f"subprocess failed: {repr(e)}",
            last_completed_step=(load_progress(run_root) or {}).get("last_completed_step", 0),
            current_image=str(current_image),
            prev_mask_path="",
        )
        raise
    except Exception as e:
        final_status = "failed"
        mark_status(
            run_root,
            "failed",
            f"unexpected error: {repr(e)}",
            last_completed_step=(load_progress(run_root) or {}).get("last_completed_step", 0),
            current_image=str(current_image),
            prev_mask_path="",
        )
        raise

    return final_status, first_depth_npy


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 2: Prepare cut objects for 3D
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_prepare_3dready(*, run_root: Path) -> None:
    logi("=== Preparing cut objects for 3D ===")

    object_src_dir = run_root / "cutting" / "object_pngs"
    object_dst_root = run_root / "object_3dready"
    object_dst_root.mkdir(parents=True, exist_ok=True)

    imgs = sorted([
        p for p in object_src_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        and "overlay" not in p.stem.lower()
        and "mask" not in p.stem.lower()
    ]) if object_src_dir.exists() else []

    if not imgs:
        logi(f"[3D-prep] No cut-out images found in: {object_src_dir}")
        return

    written = 0
    for src in imgs:
        subdir = object_dst_root / src.stem
        subdir.mkdir(parents=True, exist_ok=True)

        dst_stem = subdir / f"{src.stem}_3dsrc"
        outp = process_image(
            src,
            dst_stem,
            bg="white",
            size_mode="max",
            size=1024,
            max_size=1536,
            pad=32,
            out_format="png",
            quality=98,
            subsample=0,
            lossless=1,
            sharpen=0.3,
        )
        if outp:
            logi(f"[3D-prep] {src.name} -> {outp}")
            written += 1
        else:
            logi(f"[3D-prep] Failed {src.name}")

    logi(f"[3D-prep] Wrote {written} file(s) under: {object_dst_root}")


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 3: Meshy submission
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_meshy(*, run_root: Path, cfg: Dict[str, Any], meshy_script: Path, do_meshy: bool) -> None:
    if not do_meshy:
        logging.info("[MESHY] Skipping Meshy submission (per CLI).")
        return

    object_3dready_dir = run_root / "object_3dready"
    images = _find_meshy_images(object_3dready_dir)

    if not images:
        logging.info("[MESHY] No images found to submit. Skipping.")
        return

    if _confirm_meshy(images, object_3dready_dir):
        logging.info("[MESHY] User confirmed. Submitting to Meshy...")
        try:
            _run_meshy(images, run_root, meshy_script, cfg)
        except Exception:
            logging.exception("[MESHY] Meshy submission failed.")
    else:
        logging.info("[MESHY] User skipped Meshy submission.")


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 4: Blender localisation over GLBs
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_blender_localise(
    *,
    run_root: Path,
    cfg: Dict[str, Any],
    glbs: List[Path],
    image_path: Path,
    img_id: str,
    do_blender: bool,
) -> None:
    if not do_blender:
        logging.info("[BLENDER] Skipping Blender pipeline (per CLI).")
        return

    bp = cfg.get("blender_pipeline", {}) or {}
    if not bp.get("enabled", False):
        logging.info("[BLENDER] blender_pipeline.enabled is false; skipping.")
        return

    if not glbs:
        logging.info("[BLENDER] No GLBs found. Skipping.")
        return

    final_masks_dir = run_root / "final_masks"
    scene_img = image_path
    
    blender_exe_str = str(cfg.get("blender", {}).get("exe", "")).strip()
    if not blender_exe_str:
        raise RuntimeError("Missing cfg['blender']['exe']")
    blender_exe = Path(blender_exe_str).expanduser()
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")

    blender_pipeline_script_str = str(bp.get("script", "")).strip()
    if not blender_pipeline_script_str:
        raise RuntimeError("Missing cfg['blender_pipeline']['script']")

    blender_pipeline_script = Path(blender_pipeline_script_str).expanduser()
    if not blender_pipeline_script.is_absolute():
        blender_pipeline_script = (repo_root() / blender_pipeline_script).resolve()

    if not blender_pipeline_script.exists():
        raise FileNotFoundError(f"Blender pipeline script not found: {blender_pipeline_script}")

    for glb in glbs:
        step_stem = _infer_step_stem_from_glb(glb)
        if not step_stem:
            logging.warning("[BLENDER] Could not infer step stem for %s; skipping.", glb.name)
            continue

        scene_mask = final_masks_dir / f"{step_stem}_mask.png"
        if not scene_mask.exists():
            logging.warning("[BLENDER] Missing final mask for %s (expected %s). Skipping.", glb.name, scene_mask)
            continue

        model_name = f"{img_id}_{step_stem}"
        try:
            _run_full_blender_pipeline_for_glb(
                blender_pipeline_script=blender_pipeline_script,
                blender_exe=blender_exe,
                model_name=model_name,
                glb_path=glb,
                scene_image=scene_img,
                scene_mask=scene_mask,
                run_root=run_root,
            )
            logging.info("[BLENDER] Completed localisation for %s", glb.name)
        except Exception:
            logging.exception("[BLENDER] Failed for GLB: %s", glb)


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 5: Place objects
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_place_objects(
    *,
    run_root: Path,
    image_path: Path,
    img_id: str,
    glbs: List[Path],
    cfg: Dict[str, Any],
) -> Optional[Path]:
    place_cfg = cfg.get("placement", {}) or {}
    if not place_cfg.get("enabled", False):
        logging.info("[PLACE] placement.enabled is false; skipping placement")
        return None

    if not glbs:
        logging.info("[PLACE] No GLBs found; skipping placement.")
        return None
    
    blender_exe_str = str(cfg.get("blender", {}).get("exe", "")).strip()
    if not blender_exe_str:
        raise RuntimeError("Missing cfg['blender']['exe']")
    blender_exe = Path(blender_exe_str).expanduser()
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")

    placement_script_rel = str(place_cfg.get("script", "")).strip()
    if not placement_script_rel:
        raise RuntimeError("Missing cfg['placement']['script']")
    placement_script = (repo_root() / placement_script_rel).resolve()
    if not placement_script.exists():
        raise FileNotFoundError(f"Placement script not found: {placement_script}")

    out_dir = run_root / "blender" / "placed_scene"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_blend = out_dir / "scene.blend"

    # IMPORTANT: rebuild placed scene from scratch each run
    if out_blend.exists():
        logging.info("[PLACE] Removing previous placed scene to avoid duplicate placements: %s", out_blend)
        out_blend.unlink()

    collection = str(place_cfg.get("collection", "PlacedObjects"))
    mesh_base_scale = float(place_cfg.get("mesh_base_scale", 1.0))
    scale_mult = float(place_cfg.get("scale_mult", 1.0))
    prefer = str(place_cfg.get("prefer", "sim3"))
    reuse_camera = bool(place_cfg.get("reuse_camera", True))
    set_intrinsics = bool(place_cfg.get("set_intrinsics", False))
    force_camera_identity = bool(place_cfg.get("force_camera_identity", False))

    # Deduplicate by step stem
    glbs_by_step: Dict[str, Path] = {}
    for glb in glbs:
        step_stem = _infer_step_stem_from_glb(glb)
        if not step_stem:
            logging.warning("[PLACE] Could not infer step stem for %s; skipping.", glb.name)
            continue

        if step_stem in glbs_by_step:
            logging.warning(
                "[PLACE] Duplicate GLB for %s. Keeping %s and skipping %s",
                step_stem, glbs_by_step[step_stem].name, glb.name
            )
            continue

        glbs_by_step[step_stem] = glb

    if not glbs_by_step:
        logging.info("[PLACE] No valid GLBs remained after deduplication.")
        return None

    placed_any = False

    for step_stem, glb in sorted(glbs_by_step.items()):
        model_name = f"{img_id}_{step_stem}"
        pose_packet = run_root / "blender" / model_name / "full_scene_localisation" / "pose_packet.json"
        if not pose_packet.exists():
            logging.warning("[PLACE] Missing pose_packet for %s; skipping.", glb.name)
            continue

        in_blend = out_blend if out_blend.exists() else None

        logging.info("[PLACE] Placing step=%s glb=%s", step_stem, glb.name)

        _run_place_object_from_pose_packet(
            blender_exe=blender_exe,
            placement_script=placement_script,
            mesh_glb=glb,
            pose_packet=pose_packet,
            scene_image=image_path,
            out_blend=out_blend,
            in_blend=in_blend,
            collection=collection,
            mesh_base_scale=mesh_base_scale,
            scale_mult=scale_mult,
            prefer=prefer,
            reuse_camera=reuse_camera,
            set_intrinsics=set_intrinsics,
            force_camera_identity=force_camera_identity,
        )

        placed_any = True

    if not placed_any:
        logging.info("[PLACE] No objects were placed (no pose_packets matched).")
        return None

    logging.info("[PLACE] Final placed scene: %s", out_blend)
    return out_blend

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 6: Postprocess placed objects
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_postprocess_objects(*, placed_blend: Path, cfg: Dict[str, Any]) -> None:
    place_cfg = cfg.get("placement", {}) or {}
    
    blender_exe = Path(str(cfg.get("blender", {}).get("exe", ""))).expanduser()
    if not blender_exe.exists():
        logging.warning("[POST] Blender exe missing; skipping postprocess.")
        return

    postprocess_script = (repo_root() / "object_placement" / "blender" / "upright_flatten_selected.py").resolve()
    if not postprocess_script.exists():
        logging.warning("[POST] postprocess script missing: %s", postprocess_script)
        return

    _run_blender_postprocess_upright_flat(
        blender_exe=blender_exe,
        blend_path=placed_blend,
        postprocess_script=postprocess_script,
        collection=str(place_cfg.get("collection", "PlacedObjects")),
        max_dim=float(place_cfg.get("postprocess_max_dim", 0.35)),
        bottom_band_frac=float(place_cfg.get("postprocess_bottom_band_frac", 0.02)),
        twist_deg=float(place_cfg.get("postprocess_twist_deg", 0.0)),
        target_max_dim=float(place_cfg.get("postprocess_target_max_dim", 0.0)),
        rescale_only_if_smaller=bool(place_cfg.get("postprocess_rescale_only_if_smaller", True)),
    )
    logging.info("[POST] Post-process completed.")


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# STAGE 7: Marble + Align + Room integrate
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stage_room_align_and_integrate(
    *,
    runs_root: Path,
    run_root: Path,
    image_path: Path,
    img_id: str,
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    pipeline_cfg: Dict[str, Any],
) -> None:
    placed_scene_blend = run_root / "blender" / "placed_scene" / "scene.blend"
    if not placed_scene_blend.exists():
        logging.info("[ROOM] No placed scene (.blend) found -> skipping room integration.")
        return

    room_collider_glb: Optional[Path] = None

    existing = _find_existing_room_collider(runs_root=runs_root, run_root=run_root, img_id=img_id)
    if existing is not None:
        room_collider_glb = _copy_collider_into_current_run(existing, run_root)

    elif args.skip_marble:
        logging.info("[ROOM] --skip-marble set and no existing collider found. Skipping Marble.")
        return

    else:
        if _confirm_marble(image_path):
            logging.info("[ROOM] User confirmed: running Gemini empty-room + Marble room generation")

            empty_room_img = None
            bounded_room_img = None
            try:
                empty_room_img, bounded_room_img = _run_empty_room_gemini_full(
                    original_image=image_path,
                    run_root=run_root,
                    cfg=cfg,
                )
            except Exception:
                logging.exception("[ROOM] Gemini empty-room/bounded-room step failed")

            #Commented out code sends 2 images, one for just the empty image, and the other was an attempt to constrain the environment through a second wall and door image.
            room_inputs = [empty_room_img] if empty_room_img is not None and Path(empty_room_img).exists() else []
            #room_inputs = [p for p in [empty_room_img, bounded_room_img] if p is not None and Path(p).exists()]

            if room_inputs:
                try:
                    room_collider_glb = _run_marble_room_from_images(
                        room_images=room_inputs,
                        run_root=run_root,
                        cfg=cfg,
                    )
                except Exception:
                    logging.exception("[ROOM] Marble step failed")
                    return
            else:
                logging.info("[ROOM] Skipping Marble because no room input images were created")
                return
        else:
            logging.info("[ROOM] Skipping as user did not confirm")
            return

    if not room_collider_glb or not Path(room_collider_glb).exists():
        logging.info("[ROOM] No room_collider.glb available, skipping room pipeline.")
        return

    try:
        outputs = run_room_pipeline(
            run_root=run_root,
            image_path=image_path,
            placed_scene_blend=placed_scene_blend,
            room_glb=Path(room_collider_glb),
            cfg=cfg,
            ui_url=pipeline_cfg.get("ui_url", "http://127.0.0.1:8000"),
            python_exe=sys.executable,
            wait_for_manual_align=True,
            depth_source_tag="original",
        )

        final_blend = outputs.get("final_blend")
        if final_blend:
            logging.info("[ROOM] Full room pipeline done. Final scene: %s", final_blend)

    except Exception:
        logging.exception("[ROOM] Room pipeline failed")


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def main() -> int:
    setup_logging()

    cfg = load_config(repo_root())

    runs_root = Path(cfg.get("paths", {}).get("runs_root", "Runs")).expanduser()
    if not runs_root.is_absolute():
        runs_root = (repo_root() / runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    logging.info("[CFG] runs_root=%s", runs_root)

    parser = build_arg_parser(cfg)
    args = parser.parse_args()

    if not args.sam_checkpoint:
        raise ValueError("SAM checkpoint path is empty. Set it in config/local.json under sam.checkpoint or pass --sam-checkpoint.")
    sam_ckpt_path = Path(args.sam_checkpoint).expanduser()
    if not sam_ckpt_path.is_absolute():
        sam_ckpt_path = (repo_root() / sam_ckpt_path).resolve()

    image_path = Path(args.image).expanduser().resolve()
    logi(f"[INPUT] User selected image: {image_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    pipeline_cfg = build_pipeline_cfg(cfg, args, sam_ckpt_path)

    hash_cfg = dict(pipeline_cfg)
    hash_cfg.pop("review_mode", None)
    hash_cfg.pop("ui_url", None)

    run_root, img_id, cfg_id = make_run_root(runs_root, image_path, hash_cfg, suffix="inpaint")
    write_json(run_root / "config_used.json", pipeline_cfg)
    logging.info("[RUN] run_root=%s", run_root)

    depth_script = repo_root() / "object_removal" / "depth_scripts" / "da3_large_depth.py"
    panoptic_script = repo_root() / "object_removal" / "segmentation_scripts" / "sam_to_panoptic_clip.py"
    nearest_script = repo_root() / "object_removal" / "segmentation_scripts" / "nearest_object_from_depth_panoptic.py"
    cutting_script = repo_root() / "object_removal" / "cutting_scripts" / "apply_transparency_from_mask.py"
    meshy_script = repo_root() / "tools" / "meshy_image_to_3d.py"

    for p, name in [
        (depth_script, "depth_script"),
        (panoptic_script, "panoptic_script"),
        (nearest_script, "nearest_script"),
        (cutting_script, "cutting_script"),
        (meshy_script, "meshy_script"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"{name} not found: {p}")

    workflow_json = Path(pipeline_cfg["comfy"]["workflow_json"]).expanduser().resolve()

    script_paths = {
        "depth_script": depth_script,
        "panoptic_script": panoptic_script,
        "nearest_script": nearest_script,
        "cutting_script": cutting_script,
        "workflow_json": workflow_json,
    }

    final_status, _first_da3_depth = stage_iterative_inpaint(
        run_root=run_root,
        image_path=image_path,
        pipeline_cfg=pipeline_cfg,
        args=args,
        script_paths=script_paths,
        from_step=int(getattr(args, "from_step", 0) or 0),
    )
    logi(f"[FINAL] Inpaint stage finished with status: {final_status}")

    stage_prepare_3dready(run_root=run_root)

    stage_meshy(
        run_root=run_root,
        cfg=cfg,
        meshy_script=meshy_script,
        do_meshy=bool(getattr(args, "run_meshy", True)),
    )

    glbs = get_meshy_glbs(run_root)
    logging.info("[GLB] Found %d GLB(s)", len(glbs))

    stage_blender_localise(
        run_root=run_root,
        cfg=cfg,
        glbs=glbs,
        image_path=image_path,
        img_id=img_id,
        do_blender=bool(getattr(args, "run_blender", True)),
    )

    placed_blend: Optional[Path] = None
    try:
        placed_blend = stage_place_objects(
            run_root=run_root,
            image_path=image_path,
            img_id=img_id,
            glbs=glbs,
            cfg=cfg,
        )
    except Exception:
        logging.exception("[PLACE] Placement failed.")

    if placed_blend and placed_blend.exists():
        try:
            stage_postprocess_objects(placed_blend=placed_blend, cfg=cfg)
        except Exception:
            logging.exception("[POST] Postprocess failed.")

    stage_room_align_and_integrate(
        runs_root=runs_root,
        run_root=run_root,
        image_path=image_path,
        img_id=img_id,
        cfg=cfg,
        args=args,
        pipeline_cfg=pipeline_cfg,
    )

    logi(f"[FINAL] Pipeline finished with status: {final_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())