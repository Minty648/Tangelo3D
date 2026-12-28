#!/usr/bin/env python3

"""
place_object_from_pose_packet.py

Place a GLB mesh into Blender using pose_packet.json.

NEW:
- Optional --in-blend to load an existing .blend and ADD the next object into it.
- Optionally reuse existing camera and/or update intrinsics.

Pose packet convention:
  X_cv = R_cv @ X_obj + t_cv
OpenCV camera axes:  +X right, +Y down, +Z forward
Blender camera axes: +X right, +Y up,  -Z forward
Mapping:
  B = diag(1, -1, -1)
  R_bl = B @ R_cv
  t_bl = B @ t_cv

We keep camera at origin/identity so "world == camera coords" (unless you already
have a different camera transform and choose to keep it).
"""


import sys
import json
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


# -----------------------------
# Blender argv parsing (CRITICAL)
# -----------------------------
def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []

    import argparse
    ap = argparse.ArgumentParser()

    ap.add_argument("--mesh", required=True, help="Path to GLB/GLTF mesh")
    ap.add_argument("--pose", required=True, help="Path to pose_packet.json")

    # NEW: load existing scene instead of wiping it
    ap.add_argument("--in-blend", default="", help="Optional existing .blend to open and add object into")
    ap.add_argument("--collection", default="", help="Optional collection name to place imported objects into")

    ap.add_argument("--scene-image", default="", help="Optional scene image (background)")
    ap.add_argument("--out-blend", default="", help="Optional output .blend")
    ap.add_argument("--out-rgba", default="", help="Optional output render PNG (RGBA)")
    ap.add_argument("--render", action="store_true", help="Render to --out-rgba (required if set)")

    ap.add_argument("--mesh-base-scale", type=float, default=1.0, help="Unit fix for GLB if not canonical")
    ap.add_argument("--scale-mult", type=float, default=1.0, help="Extra multiplier (manual knob)")
    ap.add_argument("--prefer", choices=["sim3", "raw"], default="sim3", help="Prefer sim3 if available")

    # NEW: camera behavior
    ap.add_argument("--reuse-camera", action="store_true", help="If scene already has a camera, reuse it")
    ap.add_argument("--no-reuse-camera", dest="reuse_camera", action="store_false")
    ap.set_defaults(reuse_camera=True)

    ap.add_argument("--set-intrinsics", action="store_true", help="Set camera intrinsics from pose_packet")
    ap.add_argument("--no-set-intrinsics", dest="set_intrinsics", action="store_false")
    ap.set_defaults(set_intrinsics=True)

    ap.add_argument("--force-camera-identity", action="store_true",
                    help="Force camera location/rotation to identity (0,0,0 / no rot)")

    return ap.parse_args(argv)


# -----------------------------
# Helpers
# -----------------------------
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def open_blend_if_requested(in_blend: Path | None):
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
    # Import
    bpy.ops.import_scene.gltf(filepath=str(path))

    # GLB import usually selects imported objects; use that when possible.
    imported = list(bpy.context.selected_objects) if bpy.context.selected_objects else []
    if not imported:
        # Fallback: try to find mesh objects
        imported = [o for o in bpy.context.scene.objects if o.type in ("MESH", "EMPTY")]

    meshes = [o for o in imported if o.type == "MESH"]
    empties = [o for o in imported if o.type == "EMPTY"]

    if not meshes and not empties:
        raise RuntimeError(f"No objects imported from {path}")

    # Choose a sensible root: if there is a single top parent, use it.
    # Otherwise, parent under a new empty root.
    # First, climb parents for each imported object
    roots = []
    for o in imported:
        r = o
        while r.parent is not None:
            r = r.parent
        roots.append(r)
    roots = list(dict.fromkeys(roots))  # unique preserve order

    if len(roots) == 1:
        root = roots[0]
    else:
        root = bpy.data.objects.new("ImportedMeshRoot", None)
        target_collection.objects.link(root)
        for r in roots:
            r.parent = root

    # Move all imported roots/objects into the target collection (tidy)
    # (unlink from other collections carefully)
    def link_to_collection(obj, coll):
        if obj.name not in coll.objects:
            coll.objects.link(obj)
        # Try unlink from scene master collection to avoid duplicates
        for c in list(obj.users_collection):
            if c != coll:
                try:
                    c.objects.unlink(obj)
                except Exception:
                    pass

    # Link root and descendants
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

    # If there's any camera object in scene, optionally reuse it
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
    # Make sure repeated runs don't clash names
    existing = set(o.name for o in bpy.data.objects)
    if base not in existing:
        obj.name = base
        return
    i = 2
    while f"{base}.{i:03d}" in existing:
        i += 1
    obj.name = f"{base}.{i:03d}"


def main():
    args = parse_args()

    mesh_path = Path(args.mesh).resolve()
    pose_path = Path(args.pose).resolve()

    in_blend = Path(args.in_blend).resolve() if args.in_blend.strip() else None
    scene_img = Path(args.scene_image).resolve() if args.scene_image else None
    out_blend = Path(args.out_blend).resolve() if args.out_blend else None
    out_rgba = Path(args.out_rgba).resolve() if args.out_rgba else None

    # Scene setup
    if in_blend is not None:
        open_blend_if_requested(in_blend)
    else:
        ensure_clean_scene()

    pkt = load_json(pose_path)

    # Collection for this object (optional)
    target_collection = get_or_create_collection(args.collection)

    # Camera
    cam = get_or_make_camera(args.reuse_camera)
    if args.force_camera_identity:
        cam.location = (0.0, 0.0, 0.0)
        cam.rotation_euler = (0.0, 0.0, 0.0)
        print("[CAM] Forced camera identity transform.")

    # Intrinsics (optional)
    if args.set_intrinsics:
        K = pkt["K"]
        W = int(pkt["W"])
        H = int(pkt["H"])
        set_camera_intrinsics_from_K(cam, K, W, H)

    if scene_img is not None:
        set_camera_background_image(cam, scene_img)

    # Import mesh
    obj = import_glb(mesh_path, target_collection)
    uniquify_name(obj, f"{pkt.get('model_name','Object')}__placed")

    # Pose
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
