#!/usr/bin/env python3

#!/usr/bin/env python3
# Note:
# This script was initially generated with assistance from OpenAI Codex,
# and subsequently adapted, integrated, and tested as part of this project.
# All design decisions, modifications, and final integration into the pipeline
# were carried out by the author.


from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Iterable, Optional, Tuple

import bpy
import numpy as np
from mathutils import Matrix, Vector


# -------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    raw_argv = sys.argv[:]

    # Blender can pass script args in slightly different ways depending on platform/build.
    # We try a few strategies instead of assuming a literal "--" is always present.
    if "--" in raw_argv:
        argv = raw_argv[raw_argv.index("--") + 1:]
    else:
        # Fallback: look for the first known script flag
        known_flags = {
            "--in-blend",
            "--out-blend",
            "--depth-npy",
            "--targets",
            "--guides-collection",
            "--backwall-percentile",
            "--backwall-margin",
            "--backwall-axis",
            "--wall-size",
            "--floor-size",
            "--hide-guides",
            "--replace-existing",
            "--debug",
        }

        start_idx = None
        for i, tok in enumerate(raw_argv):
            if tok in known_flags:
                start_idx = i
                break

        argv = raw_argv[start_idx:] if start_idx is not None else []

    print("[GUIDES] raw sys.argv =", raw_argv)
    print("[GUIDES] parsed argv  =", argv)

    ap = argparse.ArgumentParser(
        description="Create manual alignment guide planes from DepthPro depth and lowest placed object."
    )

    ap.add_argument("--in-blend", required=True, help="Input .blend")
    ap.add_argument("--out-blend", required=True, help="Output .blend")
    ap.add_argument("--depth-npy", required=True, help="DepthPro metric depth .npy")
    ap.add_argument("--targets", default="PlacedObjects", help="Collection containing placed objects")
    ap.add_argument("--guides-collection", default="Guides", help="Collection for generated guide planes")

    ap.add_argument("--backwall-percentile", type=float, default=98.0)
    ap.add_argument("--backwall-margin", type=float, default=0.02)
    ap.add_argument("--backwall-axis", choices=["-Z", "+Z"], default="-Z")

    ap.add_argument("--wall-size", type=float, default=20.0)
    ap.add_argument("--floor-size", type=float, default=20.0)

    ap.add_argument("--hide-guides", action="store_true")
    ap.add_argument("--replace-existing", action="store_true")
    ap.add_argument("--debug", action="store_true")

    return ap.parse_args(argv)
# -------------------------------------------------------------
# Logging helpers
# -------------------------------------------------------------
def log(msg: str) -> None:
    print(msg)


# -------------------------------------------------------------
# Collection helpers
# -------------------------------------------------------------
def ensure_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
        log(f"[GUIDES] Created collection: {name}")
    return col


def find_layer_collection(root_layer_col: bpy.types.LayerCollection,
                          collection_name: str) -> Optional[bpy.types.LayerCollection]:
    if root_layer_col.collection.name == collection_name:
        return root_layer_col
    for child in root_layer_col.children:
        found = find_layer_collection(child, collection_name)
        if found is not None:
            return found
    return None


def set_collection_hidden(collection_name: str, hidden: bool) -> None:
    layer_col = find_layer_collection(bpy.context.view_layer.layer_collection, collection_name)
    if layer_col is not None:
        layer_col.exclude = False
        layer_col.hide_viewport = hidden
    col = bpy.data.collections.get(collection_name)
    if col is not None:
        col.hide_render = hidden


# -------------------------------------------------------------
# Scene / object helpers
# -------------------------------------------------------------
def remove_object_if_exists(name: str) -> None:
    obj = bpy.data.objects.get(name)
    if obj is not None:
        bpy.data.objects.remove(obj, do_unlink=True)
        log(f"[GUIDES] Removed existing object: {name}")


def clear_existing_guides_if_requested(replace_existing: bool) -> None:
    if not replace_existing:
        return
    remove_object_if_exists("Guide_BackWall")
    remove_object_if_exists("Guide_Floor")


def link_only_to_collection(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    # Unlink from any existing collections first
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)


def create_plane_object(
    *,
    name: str,
    collection: bpy.types.Collection,
    location: Tuple[float, float, float],
    rotation_euler: Tuple[float, float, float],
    size_x: float,
    size_y: float,
) -> bpy.types.Object:
    """
    Blender primitive plane starts as 2x2 in local XY.
    Scale is half-size in each local axis.
    """
    bpy.ops.mesh.primitive_plane_add(
        size=2.0,
        enter_editmode=False,
        align="WORLD",
        location=location,
        rotation=rotation_euler,
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_x / 2.0, size_y / 2.0, 1.0)
    link_only_to_collection(obj, collection)
    return obj


def make_material(name: str,
                  rgba: Tuple[float, float, float, float],
                  alpha_blend: bool = True) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)

    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    for n in list(nodes):
        nodes.remove(n)

    out = nodes.new(type="ShaderNodeOutputMaterial")
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")

    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Alpha"].default_value = rgba[3]
    bsdf.inputs["Roughness"].default_value = 0.4

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if alpha_blend:
        mat.blend_method = "BLEND"
        mat.shadow_method = "NONE"

    return mat


def assign_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    if obj.data is None or not hasattr(obj.data, "materials"):
        return
    mats = obj.data.materials
    if len(mats) == 0:
        mats.append(mat)
    else:
        mats[0] = mat


# -------------------------------------------------------------
# Depth helpers
# -------------------------------------------------------------
def load_depth(depth_npy: Path) -> np.ndarray:
    if not depth_npy.exists():
        raise FileNotFoundError(f"Depth file not found: {depth_npy}")
    depth = np.load(str(depth_npy))
    if depth.ndim != 2:
        raise RuntimeError(f"Expected 2D depth map, got shape={depth.shape}")
    return depth.astype(np.float32, copy=False)


def estimate_backwall_depth(depth: np.ndarray, percentile: float) -> float:
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if valid.size == 0:
        raise RuntimeError("Depth map contains no valid positive finite values")
    return float(np.percentile(valid, percentile))


# -------------------------------------------------------------
# Geometry helpers
# -------------------------------------------------------------
def iter_mesh_objects_in_collection(collection_name: str) -> Iterable[bpy.types.Object]:
    col = bpy.data.collections.get(collection_name)
    if col is None:
        return []
    return [obj for obj in col.all_objects if obj.type == "MESH"]


def world_bbox_corners(obj: bpy.types.Object) -> list[Vector]:
    mw = obj.matrix_world
    return [mw @ Vector(corner) for corner in obj.bound_box]


def find_lowest_object_y(collection_name: str) -> float:
    mesh_objs = list(iter_mesh_objects_in_collection(collection_name))
    if not mesh_objs:
        raise RuntimeError(f"No mesh objects found in collection: {collection_name}")

    lowest = None
    for obj in mesh_objs:
        try:
            corners = world_bbox_corners(obj)
        except Exception:
            continue

        obj_min_y = min(v.y for v in corners)
        if lowest is None or obj_min_y < lowest:
            lowest = obj_min_y

    if lowest is None:
        raise RuntimeError(f"Could not compute lowest Y from collection: {collection_name}")

    return float(lowest)


# -------------------------------------------------------------
# Main guide creation
# -------------------------------------------------------------
def create_guides(
    *,
    depth_npy: Path,
    targets_collection: str,
    guides_collection_name: str,
    backwall_percentile: float,
    backwall_margin: float,
    backwall_axis: str,
    wall_size: float,
    floor_size: float,
    hide_guides: bool,
    replace_existing: bool,
    debug: bool,
) -> None:
    clear_existing_guides_if_requested(replace_existing)

    guides_col = ensure_collection(guides_collection_name)

    depth = load_depth(depth_npy)
    z_back_depth = estimate_backwall_depth(depth, backwall_percentile)
    lowest_y = find_lowest_object_y(targets_collection)

    if backwall_axis == "-Z":
        backwall_z = -(z_back_depth + backwall_margin)
    else:
        backwall_z = +(z_back_depth + backwall_margin)

    if debug:
        log(f"[GUIDES] depth percentile {backwall_percentile:.3f} => {z_back_depth:.4f} m")
        log(f"[GUIDES] back wall margin              => {backwall_margin:.4f} m")
        log(f"[GUIDES] back wall axis                => {backwall_axis}")
        log(f"[GUIDES] wall guide world Z            => {backwall_z:.4f}")
        log(f"[GUIDES] lowest object world Y         => {lowest_y:.4f}")

    # Wall guide:
    # default plane lies in XY, which is what we want for a wall perpendicular to Z.
    wall = create_plane_object(
        name="Guide_BackWall",
        collection=guides_col,
        location=(0.0, 0.0, backwall_z),
        rotation_euler=(0.0, 0.0, 0.0),
        size_x=wall_size,
        size_y=wall_size,
    )

    # Floor guide:
    # rotate plane so it lies in XZ with normal along +Y.
    floor = create_plane_object(
        name="Guide_Floor",
        collection=guides_col,
        location=(0.0, lowest_y, 0.0),
        rotation_euler=(np.pi / 2.0, 0.0, 0.0),
        size_x=floor_size,
        size_y=floor_size,
    )

    wall_mat = make_material("Guide_BackWall_Mat", (1.0, 0.15, 0.15, 0.08))
    floor_mat = make_material("Guide_Floor_Mat", (0.15, 0.35, 1.0, 0.08))
    assign_material(wall, wall_mat)
    assign_material(floor, floor_mat)

    # Display settings
    wall.show_in_front = True
    floor.show_in_front = True
    wall.display_type = "TEXTURED"
    floor.display_type = "TEXTURED"

    set_collection_hidden(guides_collection_name, hide_guides)

    log(f"[GUIDES] Created wall guide:  {wall.name}")
    log(f"[GUIDES] Created floor guide: {floor.name}")
    log(f"[GUIDES] Collection: {guides_collection_name} | hidden={hide_guides}")


# -------------------------------------------------------------
# Entry
# -------------------------------------------------------------
def main() -> int:
    args = parse_args()

    in_blend = Path(args.in_blend).expanduser().resolve()
    out_blend = Path(args.out_blend).expanduser().resolve()
    depth_npy = Path(args.depth_npy).expanduser().resolve()

    if not in_blend.exists():
        raise FileNotFoundError(f"in-blend not found: {in_blend}")
    if not depth_npy.exists():
        raise FileNotFoundError(f"depth-npy not found: {depth_npy}")

    # Open source blend
    bpy.ops.wm.open_mainfile(filepath=str(in_blend))
    log(f"[GUIDES] Opened: {in_blend}")

    create_guides(
        depth_npy=depth_npy,
        targets_collection=str(args.targets),
        guides_collection_name=str(args.guides_collection),
        backwall_percentile=float(args.backwall_percentile),
        backwall_margin=float(args.backwall_margin),
        backwall_axis=str(args.backwall_axis),
        wall_size=float(args.wall_size),
        floor_size=float(args.floor_size),
        hide_guides=bool(args.hide_guides),
        replace_existing=bool(args.replace_existing),
        debug=bool(args.debug),
    )

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    log(f"[GUIDES] Saved: {out_blend}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())