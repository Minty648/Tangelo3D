#!/usr/bin/env python3

"""
place_room_from_pose_packet.py

Place a GLB/GLTF mesh into Blender using pose_packet.json, with optional:
- Snap "floor" of placed mesh to the bottom of a target collection (your existing feature)
- Snap "back wall" of placed mesh to a depth-derived back wall plane from DepthPro

Pose packet convention:
  X_cv = R_cv @ X_obj + t_cv
OpenCV camera axes:  +X right, +Y down, +Z forward
Blender camera axes: +X right, +Y up,  -Z forward
Mapping:
  B = diag(1, -1, -1)
  R_bl = B @ R_cv
  t_bl = B @ t_cv

Assumption for backwall snap:
- Camera is identity (at origin, no rotation)
- DepthPro Z is metric depth in meters along OpenCV +Z (forward)
- Blender forward is -Z
So a depth Z_wall in meters corresponds to a Blender back plane at z = -Z_wall.

IMPORTANT:
- For argparse values like -Y or -Z, use equals form:
    --down-axis=-Y
    --backwall-axis=-Z
"""

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

import sys
import json
from pathlib import Path
from typing import Optional, Tuple, List

import bpy
from mathutils import Matrix, Vector

# numpy is usually available in Blender installs; your other scripts use it.
import numpy as np


# -----------------------------
# Blender argv parsing (CRITICAL)
# -----------------------------
def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []

    import argparse
    ap = argparse.ArgumentParser(add_help=True)

    ap.add_argument("--mesh", required=True, help="Path to GLB/GLTF mesh")
    ap.add_argument("--pose", required=True, help="Path to pose_packet.json")

    ap.add_argument("--in-blend", default="", help="Optional existing .blend to open and add object into")
    ap.add_argument("--collection", default="", help="Optional collection name to place imported objects into")

    ap.add_argument("--scene-image", default="", help="Optional scene image (background)")
    ap.add_argument("--out-blend", default="", help="Optional output .blend")
    ap.add_argument("--out-rgba", default="", help="Optional output render PNG (RGBA)")
    ap.add_argument("--render", action="store_true", help="Render to --out-rgba (required if set)")

    ap.add_argument("--mesh-base-scale", type=float, default=1.0, help="Unit fix for GLB if not canonical")
    ap.add_argument("--scale-mult", type=float, default=1.0, help="Extra multiplier (manual knob)")
    ap.add_argument("--prefer", choices=["sim3", "raw"], default="sim3", help="Prefer sim3 if available")

    # camera behavior
    ap.add_argument("--reuse-camera", action="store_true", help="If scene already has a camera, reuse it")
    ap.add_argument("--no-reuse-camera", dest="reuse_camera", action="store_false")
    ap.set_defaults(reuse_camera=True)

    ap.add_argument("--set-intrinsics", action="store_true", help="Set camera intrinsics from pose_packet")
    ap.add_argument("--no-set-intrinsics", dest="set_intrinsics", action="store_false")
    ap.set_defaults(set_intrinsics=True)

    ap.add_argument("--force-camera-identity", action="store_true",
                    help="Force camera location/rotation to identity (0,0,0 / no rot)")

    # snap floor to objects (existing)
    ap.add_argument("--snap-floor-to", default="",
                    help="Collection name: snap imported object's 'floor' to bottom of objects in this collection.")
    ap.add_argument("--snap-floor-mode", choices=["robust", "min"], default="robust",
                    help="robust=mean of bottom 20%%; min=absolute lowest bottom (outlier-sensitive).")
    ap.add_argument("--down-axis", choices=["-Y", "+Y", "-Z", "+Z", "-X", "+X"], default="-Y",
                    help="Which world axis is 'down' for snapping. NOTE: use --down-axis=-Y etc.")

    # NEW: snap back wall to depth
    ap.add_argument("--snap-backwall-to-depth", default="",
                    help="Depth file: .npy (HxW float32 meters) OR .f32 (requires --depth-json).")
    ap.add_argument("--depth-json", default="",
                    help="Required if depth is .f32: JSON with {width,height,units:'meters'} (your web export).")
    ap.add_argument("--depth-mask", default="",
                    help="Optional mask PNG for selecting pixels used to estimate back wall (white=use).")
    ap.add_argument("--depth-erode", type=int, default=0,
                    help="Optional erosion (pixels) on mask to avoid edges (e.g. 20..50).")
    ap.add_argument("--depth-min", type=float, default=0.05,
                    help="Ignore depths smaller than this (meters).")
    ap.add_argument("--depth-max", type=float, default=200.0,
                    help="Ignore depths larger than this (meters).")
    ap.add_argument("--backwall-percentile", type=float, default=98.0,
                    help="Percentile of depths to use as 'back wall' (e.g. 95..99.5). Higher = further.")
    ap.add_argument("--backwall-margin", type=float, default=0.0,
                    help="Extra meters to push the room back beyond the estimated wall depth.")
    ap.add_argument("--backwall-axis", choices=["-Z", "+Z"], default="-Z",
                    help="Axis along which to place the back wall. Typically -Z. Use --backwall-axis=-Z")

    return ap.parse_args(argv)


# -----------------------------
# Helpers
# -----------------------------
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def open_blend_if_requested(in_blend: Optional[Path]):
    if in_blend is None:
        return
    if not in_blend.exists():
        raise FileNotFoundError(f"--in-blend not found: {in_blend}")
    bpy.ops.wm.open_mainfile(filepath=str(in_blend))
    print("[SCENE] Opened existing .blend:", in_blend)


def ensure_clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print("[SCENE] Started from empty scene.")


def get_or_create_collection(name: str):
    if not name.strip():
        return bpy.context.scene.collection
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
        print("[SCENE] Created collection:", name)
    return coll


def import_glb(path: Path, target_collection):
    bpy.ops.import_scene.gltf(filepath=str(path))

    imported = list(bpy.context.selected_objects) if bpy.context.selected_objects else []
    if not imported:
        imported = [o for o in bpy.context.scene.objects if o.type in ("MESH", "EMPTY")]

    meshes = [o for o in imported if o.type == "MESH"]
    empties = [o for o in imported if o.type == "EMPTY"]
    if not meshes and not empties:
        raise RuntimeError(f"No objects imported from {path}")

    roots = []
    for o in imported:
        r = o
        while r.parent is not None:
            r = r.parent
        roots.append(r)
    roots = list(dict.fromkeys(roots))

    if len(roots) == 1:
        root = roots[0]
    else:
        root = bpy.data.objects.new("ImportedMeshRoot", None)
        target_collection.objects.link(root)
        for r in roots:
            r.parent = root

    def link_to_collection(obj, coll):
        if obj.name not in coll.objects:
            coll.objects.link(obj)
        for c in list(obj.users_collection):
            if c != coll:
                try:
                    c.objects.unlink(obj)
                except Exception:
                    pass

    link_to_collection(root, target_collection)
    for o in imported:
        if o != root:
            link_to_collection(o, target_collection)

    return root


def get_or_make_camera(reuse_camera: bool):
    scene = bpy.context.scene
    if reuse_camera and scene.camera is not None:
        print("[CAM] Reusing existing scene camera:", scene.camera.name)
        return scene.camera

    if reuse_camera:
        cams = [o for o in scene.objects if o.type == "CAMERA"]
        if cams:
            scene.camera = cams[0]
            print("[CAM] Reusing existing camera object:", cams[0].name)
            return cams[0]

    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    print("[CAM] Created new camera.")
    return cam_obj


def set_camera_intrinsics_from_K(cam_obj, K, W, H, sensor_width_mm=36.0):
    scene = bpy.context.scene
    scene.render.resolution_x = int(W)
    scene.render.resolution_y = int(H)
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0

    fx = float(K[0][0])
    cx = float(K[0][2])
    cy = float(K[1][2])

    cam = cam_obj.data
    cam.type = "PERSP"
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = float(sensor_width_mm)
    cam.lens = fx * cam.sensor_width / float(W)

    cam.shift_x = (cx - W * 0.5) / float(W)
    cam.shift_y = (H * 0.5 - cy) / float(H)

    print("[CAM] W,H =", W, H)
    print("[CAM] fx,cx,cy =", fx, cx, cy)
    print("[CAM] lens(mm) =", cam.lens)
    print("[CAM] shift_x,shift_y =", cam.shift_x, cam.shift_y)


def set_camera_background_image(cam_obj, image_path: Path):
    img = bpy.data.images.load(str(image_path), check_existing=True)
    cam_data = cam_obj.data
    cam_data.show_background_images = True
    bg = cam_data.background_images.new()
    bg.image = img
    bg.display_depth = "BACK"
    bg.alpha = 1.0
    print("[CAM] Background image set:", image_path)


def setup_render_rgba(out_path: Path):
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.render.filepath = str(out_path)


# OpenCV -> Blender camera axes mapping
B_CV_TO_BL = Matrix(((1.0, 0.0, 0.0),
                     (0.0, -1.0, 0.0),
                     (0.0, 0.0, -1.0)))


def pick_pose_from_packet(pkt: dict, prefer="sim3"):
    if prefer == "sim3" and pkt.get("R_sim3") is not None and pkt.get("t_sim3") is not None and pkt.get("scale_sim3") is not None:
        R = Matrix(pkt["R_sim3"])
        t = Vector(pkt["t_sim3"])
        s = float(pkt["scale_sim3"])
        return R, t, s, "sim3"

    if pkt.get("t_scaled") is not None and pkt.get("R_raw") is not None:
        R = Matrix(pkt["R_raw"])
        t = Vector(pkt["t_scaled"])
        return R, t, 1.0, "pnp_scaled_t"

    if pkt.get("R_raw") is not None and pkt.get("t_raw") is not None:
        R = Matrix(pkt["R_raw"])
        t = Vector(pkt["t_raw"])
        return R, t, 1.0, "pnp_raw"

    raise RuntimeError("pose_packet missing usable pose (need R_sim3/t_sim3/scale_sim3 or R_raw/t_raw).")


def apply_object_transform(obj, R_cv: Matrix, t_cv: Vector, s_pose: float, mesh_base_scale: float, scale_mult: float):
    R_bl = B_CV_TO_BL @ R_cv
    t_bl = B_CV_TO_BL @ t_cv

    total_scale = float(s_pose) * float(mesh_base_scale) * float(scale_mult)

    T = Matrix.Translation(t_bl)
    R4 = R_bl.to_4x4()
    S4 = Matrix.Diagonal((total_scale, total_scale, total_scale, 1.0))

    obj.matrix_world = T @ R4 @ S4

    print("[OBJ] total_scale =", total_scale)
    print("[OBJ] t_bl =", (t_bl.x, t_bl.y, t_bl.z))


def uniquify_name(obj, base: str):
    existing = set(o.name for o in bpy.data.objects)
    if base not in existing:
        obj.name = base
        return
    i = 2
    while f"{base}.{i:03d}" in existing:
        i += 1
    obj.name = f"{base}.{i:03d}"


# -----------------------------
# Snap floor (your existing)
# -----------------------------
def _axis_index_and_sign(axis: str) -> Tuple[int, float]:
    axis = axis.strip().upper()
    sign = -1.0 if axis.startswith("-") else 1.0
    a = axis[-1]
    idx = {"X": 0, "Y": 1, "Z": 2}[a]
    return idx, sign


def _collection_objects_recursive(coll: bpy.types.Collection) -> List[bpy.types.Object]:
    out = list(coll.objects)
    for child in coll.children:
        out.extend(_collection_objects_recursive(child))
    return out


def _obj_world_minmax_along_axis_bbox(obj: bpy.types.Object, idx: int) -> Tuple[float, float]:
    if not obj.bound_box:
        return (float("inf"), float("-inf"))
    vals = []
    for corner in obj.bound_box:
        w = obj.matrix_world @ Vector(corner)
        vals.append(w[idx])
    return min(vals), max(vals)


def snap_floor_to_collection(
    moved_root: bpy.types.Object,
    targets_collection_name: str,
    down_axis: str = "-Y",
    mode: str = "robust"
) -> float:
    coll = bpy.data.collections.get(targets_collection_name)
    if coll is None:
        raise RuntimeError(f"[SNAP] Collection not found: {targets_collection_name}")

    idx, sign = _axis_index_and_sign(down_axis)

    def floor_value(minv: float, maxv: float) -> float:
        return minv if sign < 0 else maxv

    mn, mx = _obj_world_minmax_along_axis_bbox(moved_root, idx)
    moved_floor = floor_value(mn, mx)

    objs = [o for o in _collection_objects_recursive(coll) if o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"[SNAP] No MESH objects found in collection: {targets_collection_name}")

    floors = []
    for o in objs:
        mn, mx = _obj_world_minmax_along_axis_bbox(o, idx)
        fv = floor_value(mn, mx)
        if np.isfinite(fv):
            floors.append(float(fv))

    if not floors:
        raise RuntimeError(f"[SNAP] Could not compute any target floors in: {targets_collection_name}")

    floors.sort()
    if mode == "min":
        target_floor = floors[0] if sign < 0 else floors[-1]
    else:
        k = max(1, int(0.2 * len(floors)))
        subset = floors[:k] if sign < 0 else floors[-k:]
        target_floor = sum(subset) / len(subset)

    delta = float(target_floor - moved_floor)

    # translate root in world along that axis
    axis_vec = Vector((0.0, 0.0, 0.0))
    axis_vec[idx] = 1.0
    moved_root.matrix_world.translation += axis_vec * delta

    print(f"[SNAP-FLOOR] down_axis={down_axis} mode={mode}")
    print(f"[SNAP-FLOOR] moved_floor={moved_floor:.6f} target_floor={target_floor:.6f} delta={delta:.6f}")
    return delta


# -----------------------------
# NEW: Snap back wall to depth
# -----------------------------
def load_depth_any(depth_path: Path, depth_json: Optional[Path]) -> Tuple[np.ndarray, int, int]:
    """
    Returns depth array (H,W) float32 in meters.
    Supports:
      - .npy : direct (H,W)
      - .f32 : raw float32 buffer (requires depth_json with width/height)
    """
    if not depth_path.exists():
        raise FileNotFoundError(depth_path)

    if depth_path.suffix.lower() == ".npy":
        arr = np.load(str(depth_path))
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2:
            raise RuntimeError(f"Depth .npy must be HxW, got shape {arr.shape}")
        H, W = int(arr.shape[0]), int(arr.shape[1])
        return arr, W, H

    if depth_path.suffix.lower() == ".f32":
        if depth_json is None or (not depth_json.exists()):
            raise RuntimeError("Depth is .f32, you must provide --depth-json with width/height.")
        meta = json.loads(depth_json.read_text(encoding="utf-8"))
        W = int(meta["width"])
        H = int(meta["height"])
        buf = depth_path.read_bytes()
        expected = W * H * 4
        if len(buf) != expected:
            raise RuntimeError(f"depth.f32 byteLength mismatch: expected {expected}, got {len(buf)}")
        arr = np.frombuffer(buf, dtype=np.float32).reshape((H, W))
        return arr, W, H

    raise RuntimeError(f"Unsupported depth file extension: {depth_path.suffix} (use .npy or .f32)")


def load_mask_png(mask_path: Path, W: int, H: int, erode_px: int) -> np.ndarray:
    """
    Loads a mask image and returns boolean mask (H,W) where True means 'use pixel'.
    White-ish pixels are treated as True.
    """
    try:
        import PIL.Image
        img = PIL.Image.open(str(mask_path)).convert("L")
        m = np.array(img, dtype=np.uint8)
    except Exception as e:
        raise RuntimeError(f"Failed to read mask PNG: {mask_path} ({e})")

    if m.shape[0] != H or m.shape[1] != W:
        raise RuntimeError(f"Mask size mismatch: mask {m.shape[1]}x{m.shape[0]} vs depth {W}x{H}")

    mask = m > 127

    if erode_px and erode_px > 0:
        # Try OpenCV erosion if available; else do nothing (safe fallback)
        try:
            import cv2
            k = int(erode_px)
            kernel = np.ones((k, k), np.uint8)
            mask_u8 = (mask.astype(np.uint8) * 255)
            er = cv2.erode(mask_u8, kernel, iterations=1)
            mask = er > 127
            print(f"[DEPTH] Eroded mask by {k}px")
        except Exception as e:
            print(f"[DEPTH] WARNING: erosion requested but cv2 not available ({e}). Skipping erosion.")

    return mask


def estimate_backwall_depth(
    depth_m: np.ndarray,
    depth_min: float,
    depth_max: float,
    percentile: float,
    mask: Optional[np.ndarray] = None
) -> float:
    d = depth_m.astype(np.float32)
    valid = np.isfinite(d) & (d > float(depth_min)) & (d < float(depth_max))
    if mask is not None:
        valid = valid & mask

    vals = d[valid]
    if vals.size < 100:
        raise RuntimeError(f"Not enough valid depth samples to estimate back wall (n={vals.size}).")

    p = float(percentile)
    p = max(0.0, min(100.0, p))
    z = float(np.percentile(vals, p))
    return z


def world_bounds_of_hierarchy(root: bpy.types.Object) -> Tuple[Vector, Vector]:
    """
    Compute world-space AABB over all MESH objects in root hierarchy.
    Returns (min_xyz, max_xyz)
    """
    objs = []
    if root.type == "MESH":
        objs.append(root)
    objs.extend([o for o in root.children_recursive if o.type == "MESH"])

    if not objs:
        # fallback: use root bbox if any
        if not root.bound_box:
            raise RuntimeError("No mesh geometry found under root for bounds.")
        objs = [root]

    mn = Vector((1e30, 1e30, 1e30))
    mx = Vector((-1e30, -1e30, -1e30))

    for o in objs:
        if not o.bound_box:
            continue
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            mn.x = min(mn.x, w.x); mn.y = min(mn.y, w.y); mn.z = min(mn.z, w.z)
            mx.x = max(mx.x, w.x); mx.y = max(mx.y, w.y); mx.z = max(mx.z, w.z)

    return mn, mx


def snap_backwall_to_depth(
    moved_root: bpy.types.Object,
    depth_path: Path,
    depth_json: Optional[Path],
    depth_mask: Optional[Path],
    depth_erode: int,
    depth_min: float,
    depth_max: float,
    percentile: float,
    backwall_axis: str,
    margin_m: float
) -> float:
    """
    Places the room so its "back wall" hits the depth-derived plane.
    With camera identity + Blender forward -Z:
      z_target = -(Z_wall + margin)
    For backwall_axis:
      - "-Z": back wall is min Z of room bbox
      - "+Z": back wall is max Z of room bbox (rare)
    """
    depth, W, H = load_depth_any(depth_path, depth_json)

    mask = None
    if depth_mask is not None and depth_mask.exists():
        mask = load_mask_png(depth_mask, W, H, depth_erode)

    z_wall = estimate_backwall_depth(depth, depth_min, depth_max, percentile, mask=mask)
    z_wall = float(z_wall)

    # Depth Z is OpenCV +Z forward, Blender forward is -Z.
    # So target plane in Blender is z = -z_wall, and we can add margin.
    if backwall_axis == "-Z":
        z_target = -(z_wall + float(margin_m))
    elif backwall_axis == "+Z":
        z_target = +(z_wall + float(margin_m))
    else:
        raise RuntimeError("backwall_axis must be -Z or +Z")

    bpy.context.view_layer.update()
    mn, mx = world_bounds_of_hierarchy(moved_root)

    z_room_back = mn.z if backwall_axis == "-Z" else mx.z
    delta = float(z_target - z_room_back)

    moved_root.matrix_world.translation += Vector((0.0, 0.0, delta))

    print(f"[SNAP-BACKWALL] depth={depth_path.name} (W={W},H={H})")
    if depth_mask is not None and depth_mask.exists():
        print(f"[SNAP-BACKWALL] mask={depth_mask.name} erode={depth_erode}px")
    print(f"[SNAP-BACKWALL] percentile={percentile:.3f}  z_wall={z_wall:.4f} m  margin={margin_m:.4f} m")
    print(f"[SNAP-BACKWALL] axis={backwall_axis}  room_back_z={z_room_back:.4f}  target_z={z_target:.4f}  delta={delta:.4f}")
    return delta


def main():
    args = parse_args()

    mesh_path = Path(args.mesh).resolve()
    pose_path = Path(args.pose).resolve()

    in_blend = Path(args.in_blend).resolve() if args.in_blend.strip() else None
    scene_img = Path(args.scene_image).resolve() if args.scene_image else None
    out_blend = Path(args.out_blend).resolve() if args.out_blend else None
    out_rgba = Path(args.out_rgba).resolve() if args.out_rgba else None

    if in_blend is not None:
        open_blend_if_requested(in_blend)
    else:
        ensure_clean_scene()

    pkt = load_json(pose_path)
    target_collection = get_or_create_collection(args.collection)

    cam = get_or_make_camera(args.reuse_camera)
    if args.force_camera_identity:
        cam.location = (0.0, 0.0, 0.0)
        cam.rotation_euler = (0.0, 0.0, 0.0)
        print("[CAM] Forced camera identity transform.")

    if args.set_intrinsics:
        K = pkt["K"]
        W = int(pkt["W"])
        H = int(pkt["H"])
        set_camera_intrinsics_from_K(cam, K, W, H)

    if scene_img is not None:
        set_camera_background_image(cam, scene_img)

    obj = import_glb(mesh_path, target_collection)
    uniquify_name(obj, f"{pkt.get('model_name','Object')}__placed")

    R_cv, t_cv, s_pose, label = pick_pose_from_packet(pkt, prefer=args.prefer)
    print("[POSE] Using:", label)

    apply_object_transform(
        obj,
        R_cv=R_cv,
        t_cv=t_cv,
        s_pose=s_pose,
        mesh_base_scale=args.mesh_base_scale,
        scale_mult=args.scale_mult,
    )

    # Snap floor (optional)
    if args.snap_floor_to.strip():
        try:
            snap_floor_to_collection(
                moved_root=obj,
                targets_collection_name=args.snap_floor_to.strip(),
                down_axis=args.down_axis,
                mode=args.snap_floor_mode,
            )
        except Exception as e:
            print("[SNAP-FLOOR] ERROR:", str(e))

    # Snap back wall to depth (optional)
    if args.snap_backwall_to_depth.strip():
        try:
            depth_path = Path(args.snap_backwall_to_depth).resolve()
            depth_json = Path(args.depth_json).resolve() if args.depth_json.strip() else None
            depth_mask = Path(args.depth_mask).resolve() if args.depth_mask.strip() else None

            snap_backwall_to_depth(
                moved_root=obj,
                depth_path=depth_path,
                depth_json=depth_json,
                depth_mask=depth_mask,
                depth_erode=int(args.depth_erode),
                depth_min=float(args.depth_min),
                depth_max=float(args.depth_max),
                percentile=float(args.backwall_percentile),
                backwall_axis=args.backwall_axis,
                margin_m=float(args.backwall_margin),
            )
        except Exception as e:
            print("[SNAP-BACKWALL] ERROR:", str(e))

    # Save blend
    if out_blend is not None and str(out_blend).strip():
        out_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
        print("[OUT] Saved .blend:", out_blend)

    # Render
    if args.render:
        if out_rgba is None:
            raise RuntimeError("--render requires --out-rgba")
        out_rgba.parent.mkdir(parents=True, exist_ok=True)
        setup_render_rgba(out_rgba)
        bpy.ops.render.render(write_still=True)
        print("[OUT] Rendered:", out_rgba)


if __name__ == "__main__":
    main()
