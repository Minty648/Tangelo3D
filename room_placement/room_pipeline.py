#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PIPELINE_DIR = Path(__file__).resolve().parent          
PROJECT_ROOT = PIPELINE_DIR.parent                      

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(cmd: list[str], *, label: str) -> None:
    logging.info("[%s] Running: %s", label, " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def open_align_ui(ui_url: str, run_root: Path) -> None:
    params = {"run_root": str(run_root)}
    url = ui_url.rstrip("/") + "/align?" + urllib.parse.urlencode(params)
    logging.info("[ALIGN] Opening UI: %s", url)
    logging.info("[ALIGN] If browser is accidentally closed, please reopen at: %s", url)
    try:
        webbrowser.open(url, new=1, autoraise=True)
    except Exception as e:
        logging.warning("[ALIGN] Could not open browser automatically: %r", e)


def wait_for_align_transform(run_root: Path, *, poll_sec: float = 0.4) -> Path:
    outp = run_root / "align" / "transform.json"
    logging.info("[ALIGN] Waiting for transform file: %s", outp)
    while True:
        if outp.exists():
            logging.info("[ALIGN] Found transform.json: %s", outp)
            return outp
        time.sleep(poll_sec)


def run_depthpro(
    *,
    python_exe: str,
    depthpro_script: Path,
    image_path: Path,
    out_dir: Path,
    device: str = "cuda",
    fp16: bool = True,
) -> Tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    depth_npy = out_dir / "depth.npy"
    inv_png = out_dir / "depth_inv.png"
    meta_json = out_dir / "depth_meta.json"

    cmd = [
        python_exe,
        str(depthpro_script),
        "--image", str(image_path),
        "--out", str(inv_png),
        "--npy", str(depth_npy),
        "--meta", str(meta_json),
        "--device", str(device),
    ]
    if fp16 and device == "cuda":
        cmd.append("--fp16")

    _run(cmd, label="DEPTHPRO")

    if not depth_npy.exists():
        raise FileNotFoundError(f"DepthPro output missing: {depth_npy}")
    if not inv_png.exists():
        raise FileNotFoundError(f"DepthPro output missing: {inv_png}")
    if not meta_json.exists():
        raise FileNotFoundError(f"DepthPro output missing: {meta_json}")

    return depth_npy, inv_png, meta_json


def run_k_from_depthpro_meta(
    *,
    python_exe: str,
    k_script: Path,
    depthpro_meta: Path,
    image_path: Path,
    out_k: Path,
    hfov_fallback: float = 60.0,
) -> Path:
    out_k.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_exe,
        str(k_script),
        "--depthpro-meta", str(depthpro_meta),
        "--image", str(image_path),
        "--out", str(out_k),
        "--hfov", str(float(hfov_fallback)),
    ]
    _run(cmd, label="KJSON")

    if not out_k.exists():
        raise FileNotFoundError(f"K.json missing after generation: {out_k}")
    return out_k


def run_prep_depth_for_web(
    *,
    python_exe: str,
    prep_script: Path,
    depth_npy: Path,
    out_dir: Path,
    name: str = "depth",
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_exe,
        str(prep_script),
        "--depth-npy", str(depth_npy),
        "--out-dir", str(out_dir),
        "--name", str(name),
    ]
    _run(cmd, label="PREP_DEPTH_WEB")

    depth_f32 = out_dir / f"{name}.f32"
    depth_json = out_dir / f"{name}.json"

    if not depth_f32.exists():
        raise FileNotFoundError(f"Prepared depth .f32 missing: {depth_f32}")
    if not depth_json.exists():
        raise FileNotFoundError(f"Prepared depth .json missing: {depth_json}")

    return depth_f32, depth_json


def prepare_align_bundle(
    *,
    run_root: Path,
    photo: Path,
    room_glb: Path,
    depth_npy: Path,
    depth_meta_json: Path,
    python_exe: str,
    k_script: Path,
    prep_script: Path,
    hfov_fallback: float = 60.0,
) -> Path:
    align_dir = run_root / "align"
    align_dir.mkdir(parents=True, exist_ok=True)

    photo_copy = align_dir / "photo.png"
    room_copy = align_dir / "room_collider.glb"
    k_json = align_dir / "K.json"

    shutil.copy2(photo, photo_copy)
    shutil.copy2(room_glb, room_copy)

    run_prep_depth_for_web(
        python_exe=python_exe,
        prep_script=prep_script,
        depth_npy=depth_npy,
        out_dir=align_dir,
        name="depth",
    )

    run_k_from_depthpro_meta(
        python_exe=python_exe,
        k_script=k_script,
        depthpro_meta=depth_meta_json,
        image_path=photo,
        out_k=k_json,
        hfov_fallback=hfov_fallback,
    )

    return align_dir


def run_transform_to_pose_packet(
    *,
    python_exe: str,
    transform_to_pose_script: Path,
    transform_json: Path,
    k_json: Path,
    out_pose_packet: Path,
    model_name: str = "MarbleRoom",
    axis_mode: str = "blender_to_gltf_rxp90",
) -> Path:
    out_pose_packet.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_exe,
        str(transform_to_pose_script),
        "--transform", str(transform_json),
        "--k", str(k_json),
        "--out", str(out_pose_packet),
        "--model-name", str(model_name),
        "--axis-mode", str(axis_mode),
    ]
    _run(cmd, label="ROOM_POSE")

    if not out_pose_packet.exists():
        raise FileNotFoundError(f"Pose packet missing: {out_pose_packet}")
    return out_pose_packet


def run_place_room_from_pose_packet_depth(
    *,
    blender_exe: Path,
    place_room_script: Path,
    room_glb: Path,
    pose_packet_room: Path,
    in_blend: Path,
    out_blend: Path,
    scene_image: Optional[Path] = None,
    room_collection: str = "Room",
    mesh_base_scale: float = 1.0,
    scale_mult: float = 1.0,
    prefer: str = "sim3",
    set_intrinsics: bool = False,
    snap_backwall_depth_npy: Optional[Path] = None,
    snap_floor_to: Optional[str] = None,
    backwall_percentile: float = 98.0,
    backwall_margin_m: float = 0.02,
    backwall_axis: str = "-Z",
) -> Path:
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")
    if not place_room_script.exists():
        raise FileNotFoundError(f"place_room script not found: {place_room_script}")
    if not room_glb.exists():
        raise FileNotFoundError(f"Room GLB not found: {room_glb}")
    if not pose_packet_room.exists():
        raise FileNotFoundError(f"Room pose packet not found: {pose_packet_room}")
    if not in_blend.exists():
        raise FileNotFoundError(f"in_blend not found: {in_blend}")

    out_blend.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(blender_exe),
        "-b",
        "--python", str(place_room_script),
        "--",
        "--in-blend", str(in_blend),
        "--mesh", str(room_glb),
        "--pose", str(pose_packet_room),
        "--collection", str(room_collection),
        "--prefer", str(prefer),
        "--mesh-base-scale", str(float(mesh_base_scale)),
        "--out-blend", str(out_blend),
    ]

    if scale_mult != 1.0:
        cmd += ["--scale-mult", str(float(scale_mult))]

    if scene_image is not None:
        cmd += ["--scene-image", str(scene_image)]

    if snap_backwall_depth_npy is not None and snap_backwall_depth_npy.exists():
        cmd += ["--snap-backwall-to-depth", str(snap_backwall_depth_npy)]

    if snap_floor_to:
        cmd += ["--snap-floor-to", str(snap_floor_to)]

    cmd += [
        "--backwall-percentile", str(float(backwall_percentile)),
        f"--backwall-axis={str(backwall_axis)}",
        "--backwall-margin", str(float(backwall_margin_m)),
    ]

    cmd += ["--set-intrinsics" if set_intrinsics else "--no-set-intrinsics"]

    _run(cmd, label="ROOM_PLACE")

    if not out_blend.exists():
        raise FileNotFoundError(f"Room placement output blend missing: {out_blend}")
    return out_blend


def run_create_depth_guides(
    *,
    blender_exe: Path,
    guides_script: Path,
    in_blend: Path,
    out_blend: Path,
    depth_npy: Path,
    targets_collection: str = "PlacedObjects",
    guides_collection: str = "Guides",
    backwall_percentile: float = 98.0,
    backwall_margin: float = 0.02,
    backwall_axis: str = "-Z",
    wall_size: float = 20.0,
    floor_size: float = 20.0,
    hide_guides: bool = True,
    replace_existing: bool = True,
    debug: bool = True,
) -> Path:
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")
    if not guides_script.exists():
        raise FileNotFoundError(f"Guides script not found: {guides_script}")
    if not in_blend.exists():
        raise FileNotFoundError(f"Input blend not found: {in_blend}")
    if not depth_npy.exists():
        raise FileNotFoundError(f"Depth npy not found: {depth_npy}")

    cmd = [
        str(blender_exe),
        "-b",
        str(in_blend),
        "--python", str(guides_script),
        "--",
        "--in-blend", str(in_blend),
        "--out-blend", str(out_blend),
        "--depth-npy", str(depth_npy),
        "--targets", str(targets_collection),
        "--guides-collection", str(guides_collection),
        "--backwall-percentile", str(float(backwall_percentile)),
        "--backwall-margin", str(float(backwall_margin)),
        f"--backwall-axis={str(backwall_axis)}",
        "--wall-size", str(float(wall_size)),
        "--floor-size", str(float(floor_size)),
    ]

    if hide_guides:
        cmd.append("--hide-guides")
    if replace_existing:
        cmd.append("--replace-existing")
    if debug:
        cmd.append("--debug")

    _run(cmd, label="GUIDES")

    if not out_blend.exists():
        raise FileNotFoundError(f"Guide output blend missing: {out_blend}")
    return out_blend

def open_blender_for_manual_room_check(
    *,
    blender_exe: Path,
    blend_path: Path,
) -> None:
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    cmd = [str(blender_exe), str(blend_path)]

    logging.info(
        "[ROOM_CHECK] Opening Blender for manual room validation: %s",
        blend_path,
    )

    # Blender can return a non-zero exit code when closed manually,
    # even after the .blend file has been saved successfully.
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        logging.warning(
            "[ROOM_CHECK] Blender exited with code %d after manual validation. "
            "Continuing because the blend file still exists.",
            result.returncode,
        )

    # Make sure the file we need still exists before continuing.
    if not blend_path.exists():
        raise FileNotFoundError(
            f"[ROOM_CHECK] Blend file missing after manual validation: {blend_path}"
        )

    logging.info(
        "[ROOM_CHECK] Manual room validation finished. Continuing pipeline with: %s",
        blend_path,
    )

def prompt_user_room_confirm() -> bool:
    print("\n" + "=" * 70)
    print("[ROOM] Manual room validation")
    print("Please inspect the room placement in Blender.")
    print("You may move / rotate / scale the ROOM to fit the guide planes.")
    print("Do not move the placed objects.")
    print("Save the .blend before continuing.")
    print("=" * 70)

    while True:
        ans = input("[ROOM] Is the room placement correct and saved? (y/n): ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please type 'y' or 'n'.")

def run_align_objects_to_floor_guide(
    *,
    blender_exe: Path,
    align_script: Path,
    in_blend: Path,
    out_blend: Path,
    floor_guide: str = "Guide_Floor",
    targets: str = "PlacedObjects",
    object_down_axis: str = "0,0,-1",
    selected_only: bool = False,
    debug: bool = True,
) -> Path:
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")
    if not align_script.exists():
        raise FileNotFoundError(f"Align script not found: {align_script}")
    if not in_blend.exists():
        raise FileNotFoundError(f"Input blend not found: {in_blend}")

    out_blend.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(blender_exe),
        "-b",
        "--python", str(align_script),
        "--",
        "--in-blend", str(in_blend),
        "--out-blend", str(out_blend),
        "--floor-guide", str(floor_guide),
        "--targets", str(targets),
        "--object-down-axis", str(object_down_axis),
    ]

    if selected_only:
        cmd.append("--selected-only")
    if debug:
        cmd.append("--debug")

    _run(cmd, label="ALIGN_TO_FLOOR_GUIDE")

    if not out_blend.exists():
        raise FileNotFoundError(f"Aligned blend missing: {out_blend}")
    return out_blend

def run_drop_objects(
    *,
    blender_exe: Path,
    drop_script: Path,
    in_blend: Path,
    out_blend: Path,
    anchors: str = "Room",
    targets: str = "PlacedObjects",
    passes: int = 12,
    margin: float = 0.0005,
    promote_to_anchors: bool = True,
    debug: bool = False,
) -> Path:
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender exe not found: {blender_exe}")
    if not drop_script.exists():
        raise FileNotFoundError(f"drop_objects script not found: {drop_script}")
    if not in_blend.exists():
        raise FileNotFoundError(f"Input blend not found: {in_blend}")

    out_blend.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(blender_exe),
        "-b",
        "--python", str(drop_script),
        "--",
        "--in-blend", str(in_blend),
        "--out-blend", str(out_blend),
        "--anchors", str(anchors),
        "--targets", str(targets),
        "--passes", str(int(passes)),
        "--margin", str(float(margin)),
    ]
    if promote_to_anchors:
        cmd.append("--promote-to-anchors")
    if debug:
        cmd.append("--debug")

    _run(cmd, label="DROP")

    if not out_blend.exists():
        raise FileNotFoundError(f"Dropped-object blend missing: {out_blend}")
    return out_blend


def run_room_pipeline(
    *,
    run_root: Path,
    image_path: Path,
    placed_scene_blend: Path,
    room_glb: Path,
    cfg: Dict[str, Any],
    ui_url: str,
    python_exe: str = sys.executable,
    wait_for_manual_align: bool = True,
    depth_source_tag: str = "original",
) -> Dict[str, Path]:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not placed_scene_blend.exists():
        raise FileNotFoundError(f"Placed scene blend not found: {placed_scene_blend}")
    if not room_glb.exists():
        raise FileNotFoundError(f"Room GLB not found: {room_glb}")


    depthpro_script = (PIPELINE_DIR / "depth_scripts" / "run_image.py").resolve()
    k_script = (PROJECT_ROOT / "tools" / "k_from_depthpro_meta.py").resolve()
    prep_script = (PROJECT_ROOT / "tools" / "prep_depth_for_web.py").resolve()
    transform_to_pose_script = (PIPELINE_DIR / "blender" / "transform_to_pose_packet_room2.py").resolve()
    place_room_script = (PIPELINE_DIR / "blender" / "place_room_from_pose_packet_depth.py").resolve()
    guides_script = (PIPELINE_DIR / "blender" / "create_depth_guides.py").resolve()
    align_to_floor_script = (PIPELINE_DIR / "blender" / "align_objects_to_floor_guide.py").resolve()
    drop_script = (PIPELINE_DIR / "blender" / "drop_objects.py").resolve()

    for p in [
        depthpro_script,
        k_script,
        prep_script,
        transform_to_pose_script,
        place_room_script,
        guides_script,
        align_to_floor_script,
        drop_script,
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Required room pipeline script not found: {p}")

    align_depth_dir = run_root / "align" / f"depthpro_{depth_source_tag}"
    depth_npy, inv_png, depth_meta = run_depthpro(
        python_exe=python_exe,
        depthpro_script=depthpro_script,
        image_path=image_path,
        out_dir=align_depth_dir,
        device=str(cfg.get("blender_pipeline", {}).get("depthpro_device", "cuda")),
        fp16=bool(cfg.get("blender_pipeline", {}).get("depthpro_fp16", True)),
    )

    align_dir = prepare_align_bundle(
        run_root=run_root,
        photo=image_path,
        room_glb=room_glb,
        depth_npy=depth_npy,
        depth_meta_json=depth_meta,
        python_exe=python_exe,
        k_script=k_script,
        prep_script=prep_script,
        hfov_fallback=float(cfg.get("align", {}).get("hfov_fallback", 60.0)),
    )

    transform_json = align_dir / "transform.json"
    k_json = align_dir / "K.json"
    pose_packet_room = align_dir / "pose_packet_room.json"

    if not transform_json.exists():
        open_align_ui(ui_url, run_root)
        if wait_for_manual_align:
            wait_for_align_transform(run_root)
        else:
            logging.info("[ALIGN] transform.json not present yet. Exiting after bundle preparation.")
            return {
                "align_dir": align_dir,
                "depth_npy": depth_npy,
                "depth_inv_png": inv_png,
                "depth_meta_json": depth_meta,
                "k_json": k_json,
            }

    run_transform_to_pose_packet(
        python_exe=python_exe,
        transform_to_pose_script=transform_to_pose_script,
        transform_json=transform_json,
        k_json=k_json,
        out_pose_packet=pose_packet_room,
        model_name="MarbleRoom",
        axis_mode=str(cfg.get("align", {}).get("axis_mode", "blender_to_gltf_rxp90")),
    )

    place_cfg = cfg.get("placement", {}) or {}
    marble_cfg = cfg.get("marble_room", {}) or {}
    drop_cfg = cfg.get("drop", {}) or {}

    #blender_exe = Path(str(place_cfg.get("blender_exe", ""))).expanduser()
    #if not blender_exe.exists():
        #raise FileNotFoundError(f"Blender exe missing: {blender_exe}")
    
    blender_exe_str = str(
        place_cfg.get("blender_exe")
        or cfg.get("blender", {}).get("exe", "")
    ).strip()

    if not blender_exe_str:
        raise FileNotFoundError("Blender executable is not configured.")

    blender_exe = Path(blender_exe_str).expanduser()

    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender exe missing: {blender_exe}")

    room_stage_blend = run_root / "blender" / "placed_scene" / "scene_with_room.blend"
    room_guides_blend = run_root / "blender" / "placed_scene" / "scene_with_room_guides.blend"
    dropped_blend = run_root / "blender" / "placed_scene" / "scene_with_room_and_dropped.blend"

    # -----------------------------------------------------------------
    # 1) Place room automatically as an initial guess
    # -----------------------------------------------------------------
    run_place_room_from_pose_packet_depth(
        blender_exe=blender_exe,
        place_room_script=place_room_script,
        room_glb=room_glb,
        pose_packet_room=pose_packet_room,
        in_blend=placed_scene_blend,
        out_blend=room_stage_blend,
        scene_image=image_path,
        room_collection="Room",
        mesh_base_scale=float(marble_cfg.get("mesh_base_scale", 1.0)),
        scale_mult=float(marble_cfg.get("scale_mult", 1.0)),
        prefer=str(marble_cfg.get("prefer", "sim3")),
        set_intrinsics=bool(marble_cfg.get("set_intrinsics", False)),
        snap_backwall_depth_npy=depth_npy,
        snap_floor_to=None,  # keep objects fixed; do not finalise floor relationship yet
        backwall_percentile=float(marble_cfg.get("backwall_percentile", 98.0)),
        backwall_margin_m=float(marble_cfg.get("backwall_margin_m", 0.02)),
        backwall_axis=str(marble_cfg.get("backwall_axis", "-Z")),
    )

    # -----------------------------------------------------------------
    # 2) Add guide planes for manual room validation
    # -----------------------------------------------------------------
    run_create_depth_guides(
        blender_exe=blender_exe,
        guides_script=guides_script,
        in_blend=room_stage_blend,
        out_blend=room_guides_blend,
        depth_npy=depth_npy,
        targets_collection=str(place_cfg.get("collection", "PlacedObjects")),
        guides_collection=str(marble_cfg.get("guides_collection", "Guides")),
        backwall_percentile=float(marble_cfg.get("backwall_percentile", 98.0)),
        backwall_margin=float(marble_cfg.get("backwall_margin_m", 0.02)),
        backwall_axis=str(marble_cfg.get("backwall_axis", "-Z")),
        wall_size=float(marble_cfg.get("guide_wall_size", 20.0)),
        floor_size=float(marble_cfg.get("guide_floor_size", 20.0)),
        hide_guides=bool(marble_cfg.get("hide_guides_by_default", True)),
        replace_existing=True,
        debug=bool(marble_cfg.get("debug_guides", True)),
    )

    # -----------------------------------------------------------------
    # 3) Open Blender interactively so user can validate / adjust room
    # -----------------------------------------------------------------
    open_blender_for_manual_room_check(
        blender_exe=blender_exe,
        blend_path=room_guides_blend,
    )

    confirmed = prompt_user_room_confirm()
    if not confirmed:
        logging.info("[ROOM] User did not confirm room alignment. Returning without drop stage.")
        return {
            "align_dir": align_dir,
            "depth_npy": depth_npy,
            "depth_inv_png": inv_png,
            "depth_meta_json": depth_meta,
            "k_json": k_json,
            "transform_json": transform_json,
            "pose_packet_room": pose_packet_room,
            "scene_with_room_blend": room_stage_blend,
            "scene_with_room_guides_blend": room_guides_blend,
        }

    leveled_blend = run_root / "blender" / "placed_scene" / "scene_with_room_guides_leveled.blend"

    run_align_objects_to_floor_guide(
        blender_exe=blender_exe,
        align_script=align_to_floor_script,
        in_blend=room_guides_blend,
        out_blend=leveled_blend,
        floor_guide=str(marble_cfg.get("floor_guide_name", "Guide_Floor")),
        targets=str(place_cfg.get("collection", "PlacedObjects")),
        object_down_axis=str(marble_cfg.get("object_down_axis", "0,0,-1")),
        selected_only=False,
        debug=bool(marble_cfg.get("debug_align_to_floor_guide", True)),
    )

    run_drop_objects(
        blender_exe=blender_exe,
        drop_script=drop_script,
        in_blend=leveled_blend,
        out_blend=dropped_blend,
        anchors=str(drop_cfg.get("anchors", "Room")),
        targets=str(place_cfg.get("collection", "PlacedObjects")),
        passes=int(drop_cfg.get("passes", 12)),
        margin=float(drop_cfg.get("margin", 0.0005)),
        promote_to_anchors=bool(drop_cfg.get("promote_to_anchors", True)),
        debug=bool(drop_cfg.get("debug", False)),
    )

    return {
        "align_dir": align_dir,
        "depth_npy": depth_npy,
        "depth_inv_png": inv_png,
        "depth_meta_json": depth_meta,
        "k_json": k_json,
        "transform_json": transform_json,
        "pose_packet_room": pose_packet_room,
        "scene_with_room_blend": room_stage_blend,
        "scene_with_room_guides_blend": room_guides_blend,
        "scene_with_room_guides_leveled_blend": leveled_blend,
        "final_blend": dropped_blend,
    }