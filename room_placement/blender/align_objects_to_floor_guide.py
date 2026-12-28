#!/usr/bin/env python3
from __future__ import annotations

import sys
import argparse
from pathlib import Path

import bpy
from mathutils import Vector, Matrix


def parse_args() -> argparse.Namespace:
    raw_argv = sys.argv[:]

    if "--" in raw_argv:
        argv = raw_argv[raw_argv.index("--") + 1:]
    else:
        argv = raw_argv

    ap = argparse.ArgumentParser(description="Rotate objects so their local bottom axis matches the floor guide normal.")
    ap.add_argument("--in-blend", required=True, help="Input blend file")
    ap.add_argument("--out-blend", required=True, help="Output blend file")
    ap.add_argument("--floor-guide", default="Guide_Floor", help="Floor guide object name")
    ap.add_argument("--targets", default="PlacedObjects", help="Target collection")
    ap.add_argument("--selected-only", action="store_true", help="Use selected mesh objects only")
    ap.add_argument("--object-down-axis", default="0,0,-1",
                    help="Object local 'down' axis as x,y,z (default: 0,0,-1)")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args(argv)


def log(msg: str) -> None:
    print(msg)


def parse_vec3(text: str) -> Vector:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated numbers, got: {text}")
    v = Vector(parts)
    if v.length == 0:
        raise ValueError("object-down-axis cannot be zero")
    return v.normalized()


def get_targets(collection_name: str, selected_only: bool):
    if selected_only:
        objs = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    else:
        col = bpy.data.collections.get(collection_name)
        if col is None:
            raise RuntimeError(f"Collection not found: {collection_name}")
        objs = [obj for obj in col.all_objects if obj.type == "MESH"]

    if not objs:
        raise RuntimeError("No target mesh objects found")
    return objs


def get_floor_normal(floor_obj):
    return (floor_obj.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()


def rotate_about_origin_only(obj, rot4):
    loc = obj.matrix_world.translation.copy()
    t1 = Matrix.Translation(-loc)
    t2 = Matrix.Translation(loc)
    obj.matrix_world = t2 @ rot4 @ t1 @ obj.matrix_world


def align_object_bottom_to_floor(obj, floor_normal_world, object_down_axis_local, debug=False):
    obj_down_world = (obj.matrix_world.to_3x3() @ object_down_axis_local).normalized()
    target_down_world = floor_normal_world.normalized()

    angle = obj_down_world.angle(target_down_world)
    angle_deg = angle * 180.0 / 3.141592653589793

    if angle < 1e-8:
        if debug:
            log(f"[ROT] {obj.name}: already aligned")
        return

    rot = obj_down_world.rotation_difference(target_down_world).to_matrix().to_4x4()
    rotate_about_origin_only(obj, rot)

    if debug:
        log(f"[ROT] {obj.name}: rotated {angle_deg:.3f} deg")


def main() -> int:
    args = parse_args()

    in_blend = Path(args.in_blend).expanduser().resolve()
    out_blend = Path(args.out_blend).expanduser().resolve()

    if not in_blend.exists():
        raise FileNotFoundError(f"in-blend not found: {in_blend}")

    bpy.ops.wm.open_mainfile(filepath=str(in_blend))
    log(f"[ROT] Opened: {in_blend}")

    floor_obj = bpy.data.objects.get(args.floor_guide)
    if floor_obj is None:
        raise RuntimeError(f"Floor guide not found: {args.floor_guide}")

    floor_normal = get_floor_normal(floor_obj)
    object_down_axis_local = parse_vec3(args.object_down_axis)

    if args.debug:
        log(f"[ROT] Floor normal = {tuple(round(v, 5) for v in floor_normal)}")
        log(f"[ROT] Object down axis = {tuple(round(v, 5) for v in object_down_axis_local)}")

    targets = get_targets(args.targets, args.selected_only)

    for obj in targets:
        try:
            align_object_bottom_to_floor(
                obj=obj,
                floor_normal_world=floor_normal,
                object_down_axis_local=object_down_axis_local,
                debug=args.debug,
            )
        except Exception as e:
            log(f"[ROT] ERROR on {obj.name}: {e!r}")

    bpy.context.view_layer.update()

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    log(f"[ROT] Saved: {out_blend}")
    log("[ROT] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())