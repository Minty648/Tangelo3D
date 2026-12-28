#!/usr/bin/env python3

"""
upright_flatten_selected.py

Blender headless-friendly postprocess script to:
- Make objects upright (WORLD_UP = +Y)
- Preserve camera-facing yaw
- Level the base (bottom plane) while restoring yaw (so it doesn't "shift rotation")
- Optional tiny twist around camera forward axis
- Optional uniform rescale (target max dimension), with safety gates

Your coord system:
  +Y up, -Y down, Z depth
"""

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

import bpy
import math
from mathutils import Vector, Matrix, Quaternion
import sys
import argparse

# ------------------------------------------------------------
# Your coord system:
# +Y up, -Y down, Z depth
# ------------------------------------------------------------
WORLD_UP = Vector((0, 1, 0))

AXES = [
    Vector(( 1, 0, 0)),
    Vector((-1, 0, 0)),
    Vector(( 0, 1, 0)),
    Vector(( 0,-1, 0)),
    Vector(( 0, 0, 1)),
    Vector(( 0, 0,-1)),
]

def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()

    # selection filters
    p.add_argument("--collection", default="", help="Only process objects in this collection")
    p.add_argument("--name-contains", default="", help="Only process objects whose name contains this substring")
    p.add_argument("--use-selection", action="store_true", help="Process selected objects (default if no filters given)")

    # size gate
    p.add_argument("--max-dim", type=float, default=0.35,
                   help="Only process objects with max dimension <= this (scene units)")

    # orientation params
    p.add_argument("--twist-deg", type=float, default=0.0,
                   help="Optional small twist around camera forward axis")
    p.add_argument("--bottom-band-frac", type=float, default=0.02,
                   help="Bottom band thickness as fraction of bbox height")
    p.add_argument("--min-bottom-pts", type=int, default=12,
                   help="Minimum points for bottom estimate")

    # optional rescale
    p.add_argument("--target-max-dim", type=float, default=0.0,
                   help="If >0, uniformly scale object so its max dimension becomes this value (scene units).")
    p.add_argument("--rescale-only-if-smaller", action="store_true",
                   help="Only rescale if object max_dim is smaller than target.")
    p.add_argument("--rescale-only-if-larger", action="store_true",
                   help="Only rescale if object max_dim is larger than target.")

    # saving (IMPORTANT for -b)
    p.add_argument("--save", action="store_true", help="Save the .blend after processing (in-place).")
    p.add_argument("--save-as", default="", help="Optional: save to a new .blend path.")

    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)

def project_to_plane(v: Vector, n: Vector) -> Vector:
    return v - v.project(n)

def signed_angle_around_axis(v_from: Vector, v_to: Vector, axis: Vector) -> float:
    """
    Signed angle to rotate v_from -> v_to around 'axis' (right-hand rule).
    v_from and v_to should be in plane orthogonal to axis (or close).
    """
    v_from = v_from.normalized()
    v_to = v_to.normalized()
    axis = axis.normalized()
    cross = v_from.cross(v_to)
    sin = cross.dot(axis)
    cos = max(-1.0, min(1.0, v_from.dot(v_to)))
    return math.atan2(sin, cos)

def object_max_dim(obj: bpy.types.Object) -> float:
    d = obj.dimensions
    return max(d.x, d.y, d.z)

def bottom_plane_normal_world(obj: bpy.types.Object, up_axis: Vector, band_frac: float, min_pts: int):
    """
    Estimate a bottom plane normal in WORLD space using vertices in a bottom band.
    Returns a WORLD-space normal pointing roughly upward, or None.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    mesh = obj_eval.to_mesh()
    try:
        MW = obj.matrix_world
        verts_w = [MW @ v.co for v in mesh.vertices]
        if len(verts_w) < 3:
            return None

        hs = [v.dot(up_axis) for v in verts_w]
        h_min = min(hs)
        h_max = max(hs)
        height = max(1e-9, (h_max - h_min))
        band = max(1e-6, band_frac * height)

        bottom_pts = [verts_w[i] for i, h in enumerate(hs) if (h - h_min) <= band]
        if len(bottom_pts) < min_pts:
            return None

        # Farthest-triangle normal (fast + decent for planar bases)
        p0 = bottom_pts[0]
        p1 = max(bottom_pts, key=lambda p: (p - p0).length)
        v01 = (p1 - p0)
        if v01.length < 1e-9:
            return None
        v01n = v01.normalized()

        def dist_to_line(p: Vector) -> float:
            d = p - p0
            return (d - d.dot(v01n) * v01n).length

        p2 = max(bottom_pts, key=dist_to_line)
        v02 = (p2 - p0)
        n = v01.cross(v02)
        if n.length < 1e-9:
            return None
        n.normalize()

        # ensure it points upward-ish
        if n.dot(up_axis) < 0:
            n.negate()

        return n
    finally:
        obj_eval.to_mesh_clear()

def pick_objects(args):
    if args.collection:
        col = bpy.data.collections.get(args.collection)
        if not col:
            raise RuntimeError(f"Collection not found: {args.collection}")
        return [o for o in col.all_objects if o.type == "MESH"]

    if args.name_contains:
        needle = args.name_contains.lower()
        return [o for o in bpy.data.objects if o.type == "MESH" and needle in o.name.lower()]

    # default: selection
    return [o for o in bpy.context.selected_objects if o.type == "MESH"]

def main():
    args = parse_args()

    # sanity: both gates set is odd (not fatal)
    if args.rescale_only_if_smaller and args.rescale_only_if_larger and args.debug:
        print("[WARN] Both --rescale-only-if-smaller and --rescale-only-if-larger set; scaling will usually do nothing.")

    cam = bpy.context.scene.camera
    if cam is None:
        raise RuntimeError("Scene has no camera")

    cam_R = cam.matrix_world.to_3x3()
    cam_forward = -(cam_R @ Vector((0, 0, 1))).normalized()

    objs = pick_objects(args)
    if not objs:
        raise RuntimeError("No mesh objects found for processing (check filters/selection).")

    processed = 0
    skipped = 0

    for obj in objs:
        md = object_max_dim(obj)
        if md > args.max_dim:
            skipped += 1
            if args.debug:
                print(f"[SKIP] {obj.name}: max_dim={md:.3f} > {args.max_dim:.3f}")
            continue

        # Optional rescale factor (uniform)
        scale_factor = 1.0
        if args.target_max_dim and args.target_max_dim > 0:
            target = float(args.target_max_dim)
            if md > 1e-9:
                want = target / md

                # Safety gates
                if args.rescale_only_if_smaller and not (md < target):
                    want = 1.0
                if args.rescale_only_if_larger and not (md > target):
                    want = 1.0

                scale_factor = want

        MW = obj.matrix_world.copy()
        Rw = MW.to_3x3()
        loc = MW.to_translation()

        # STEP 1: best local up axis (one of +/-X, +/-Y, +/-Z)
        best_axis = None
        best_dot = -1e9
        for a in AXES:
            d = (Rw @ a).normalized().dot(WORLD_UP)
            if d > best_dot:
                best_dot = d
                best_axis = a

        # STEP 2: align up
        cur_up = (Rw @ best_axis).normalized()
        rot_up = cur_up.rotation_difference(WORLD_UP)
        R1 = rot_up.to_matrix() @ Rw

        # STEP 3: yaw to camera (in plane orthogonal to WORLD_UP)
        candidates = [a for a in AXES if abs(a.dot(best_axis)) < 0.5]
        best_fwd = None
        best_fwd_dot = -1e9

        desired = project_to_plane(cam_forward, WORLD_UP)
        if desired.length > 1e-6:
            desired.normalize()

        for f in candidates:
            f_world = (R1 @ f)
            f_proj = project_to_plane(f_world, WORLD_UP)
            if f_proj.length < 1e-6:
                continue
            f_proj.normalize()
            d = f_proj.dot(desired)
            if d > best_fwd_dot:
                best_fwd_dot = d
                best_fwd = f_proj

        if best_fwd is not None and desired.length > 1e-6:
            ang = signed_angle_around_axis(best_fwd, desired, WORLD_UP)
            yaw_q = Quaternion(WORLD_UP, ang)
            R1 = yaw_q.to_matrix() @ R1

        # STEP 4: level base without changing yaw (restore yaw exactly)
        obj.matrix_world = Matrix.Translation(loc) @ R1.to_4x4()
        n_bottom = bottom_plane_normal_world(obj, WORLD_UP, args.bottom_band_frac, args.min_bottom_pts)

        if n_bottom is not None:
            pre_fwd = project_to_plane((R1 @ Vector((0, 0, 1))), WORLD_UP)
            if pre_fwd.length > 1e-6:
                pre_fwd.normalize()

            q_level = n_bottom.rotation_difference(WORLD_UP)
            R2 = q_level.to_matrix() @ R1

            post_fwd = project_to_plane((R2 @ Vector((0, 0, 1))), WORLD_UP)
            if post_fwd.length > 1e-6 and pre_fwd.length > 1e-6:
                post_fwd.normalize()
                ang = signed_angle_around_axis(post_fwd, pre_fwd, WORLD_UP)
                yaw_restore = Quaternion(WORLD_UP, ang)
                R2 = yaw_restore.to_matrix() @ R2

            R1 = R2

        # STEP 5: optional twist around camera forward axis
        if abs(args.twist_deg) > 1e-6:
            twist_q = Quaternion(cam_forward, math.radians(args.twist_deg))
            R1 = twist_q.to_matrix() @ R1

        # FINAL: apply rotation + optional uniform scale (keep location)
        S = Matrix.Scale(scale_factor, 4)
        obj.matrix_world = Matrix.Translation(loc) @ R1.to_4x4() @ S

        processed += 1
        if args.debug:
            print(f"[OK] {obj.name}: max_dim={md:.3f} scale={scale_factor:.4f}")

    # Save the file if requested (IMPORTANT for -b)
    if args.save_as:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_as)
        if args.debug:
            print(f"[SAVE] Saved as: {args.save_as}")
    elif args.save:
        bpy.ops.wm.save_mainfile()
        if args.debug:
            print("[SAVE] Saved mainfile (in-place).")

    print(f"Done. processed={processed} skipped={skipped} (max_dim={args.max_dim})")

if __name__ == "__main__":
    main()