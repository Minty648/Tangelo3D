#!/usr/bin/env python3
"""
drop_objects.py

Assumes:
- Up is +Y
- Down is -Y
- Translate only (no rotation/physics)
"""

import sys
import argparse
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-blend", required=True)
    ap.add_argument("--out-blend", required=True)

    ap.add_argument("--anchors", default="Room")
    ap.add_argument("--targets", required=True)

    ap.add_argument("--passes", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.0005)

    ap.add_argument("--ray-start-offset", type=float, default=0.30)
    ap.add_argument("--ray-length", type=float, default=300.0)

    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--bottom-quantile", type=float, default=0.02)
    ap.add_argument("--max-samples", type=int, default=250)

    ap.add_argument("--min-hits", type=int, default=2)
    ap.add_argument("--min-hits-per-support", type=int, default=2)

    ap.add_argument("--max-ray-steps", type=int, default=12,
                    help="Max times we advance the ray past ignored hits (self-hit marching).")
    ap.add_argument("--step-eps", type=float, default=1e-3,
                    help="How far to move past a hit before casting again (world units).")

    ap.add_argument("--eps", type=float, default=1e-6)

    ap.add_argument("--promote-to-anchors", action="store_true")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args(argv)


def get_collection(name: str):
    c = bpy.data.collections.get(name)
    if c is None:
        raise RuntimeError(f"Collection not found: {name}")
    return c


def world_bbox_points(obj):
    mw = obj.matrix_world
    return [mw @ Vector(corner) for corner in obj.bound_box]


def current_bottom_y_bbox(obj):
    pts = world_bbox_points(obj)
    return min(p.y for p in pts) if pts else obj.location.y


def mesh_bottom_samples_world(obj, bottom_quantile=0.02, max_samples=200, seed=0):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    if obj_eval.type != "MESH":
        return []

    me = obj_eval.to_mesh()
    mw = obj.matrix_world
    if not me.vertices:
        obj_eval.to_mesh_clear()
        return []

    ys = np.array([(mw @ v.co).y for v in me.vertices], dtype=np.float64)
    y_thresh = np.quantile(ys, bottom_quantile)
    idx = np.where(ys <= y_thresh)[0]

    if idx.size == 0:
        obj_eval.to_mesh_clear()
        return []

    if idx.size > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_samples, replace=False)

    pts = [(mw @ me.vertices[i].co) for i in idx]
    obj_eval.to_mesh_clear()
    return pts


def footprint_samples_negy(obj, grid_n: int):
    pts = world_bbox_points(obj)
    if not pts:
        return []

    ymin = min(p.y for p in pts)
    xs = [p.x for p in pts]
    zs = [p.z for p in pts]
    xmin, xmax = min(xs), max(xs)
    zmin, zmax = min(zs), max(zs)

    samples = [
        Vector((xmin, ymin, zmin)),
        Vector((xmin, ymin, zmax)),
        Vector((xmax, ymin, zmin)),
        Vector((xmax, ymin, zmax)),
        Vector(((xmin + xmax) * 0.5, ymin, (zmin + zmax) * 0.5)),
    ]

    n = max(2, int(grid_n))
    for i in range(n):
        for j in range(n):
            u = i / (n - 1)
            v = j / (n - 1)
            x = xmin * (1 - u) + xmax * u
            z = zmin * (1 - v) + zmax * v
            samples.append(Vector((x, ymin, z)))

    # dedupe
    uniq = []
    seen = set()
    for p in samples:
        key = (round(p.x, 6), round(p.y, 6), round(p.z, 6))
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def should_ignore_hit(hit_obj, ignore_set):
    if hit_obj is None:
        return True
    cur = hit_obj
    while cur is not None:
        if cur in ignore_set:
            return True
        cur = cur.parent
    return False


def raycast_first_valid(depsgraph, origin, direction, max_dist, support_set, ignore_set, args):
    """
    March down the ray. If first hit is ignored (self/child), keep going.
    Returns (hit_obj, loc) or (None, None).
    """
    remaining = float(max_dist)
    o = origin.copy()

    for _ in range(max(1, args.max_ray_steps)):
        hit, loc, normal, face_idx, hit_obj, matrix = bpy.context.scene.ray_cast(
            depsgraph, o, direction, distance=remaining
        )
        if not hit:
            return None, None

        # If it's ignored or not in supports, step past and continue
        if should_ignore_hit(hit_obj, ignore_set) or (hit_obj not in support_set):
            # move a tiny step past the hit point along the ray direction
            step = max(args.step_eps, 1e-6)
            new_o = loc + direction * step
            traveled = (new_o - o).length
            remaining -= traveled
            if remaining <= 0:
                return None, None
            o = new_o
            continue

        return hit_obj, loc

    return None, None


def cast_hits_grouped(samples, bottom_y, support_set, ignore_set, args, depsgraph):
    hits = {}
    direction = Vector((0.0, -1.0, 0.0))

    for p in samples:
        origin = Vector((p.x, p.y + args.ray_start_offset, p.z))

        hit_obj, loc = raycast_first_valid(
            depsgraph, origin, direction, args.ray_length, support_set, ignore_set, args
        )
        if hit_obj is None:
            continue

        y = float(loc.y)
        if y > bottom_y + 1e-4:
            continue

        hits.setdefault(hit_obj, []).append(y)

    return hits


def pick_best_support(hits_by_obj, min_hits_per_support):
    best_obj, best_y, best_n = None, None, 0
    for obj, ys in hits_by_obj.items():
        n = len(ys)
        if n < min_hits_per_support:
            continue
        y_obj = max(ys)  # highest surface hit on that object
        if (best_y is None) or (y_obj > best_y):
            best_obj, best_y, best_n = obj, y_obj, n
    return best_obj, best_y, best_n


def promote_to_anchors(obj, anchors_coll, targets_coll):
    if obj.name not in anchors_coll.objects:
        anchors_coll.objects.link(obj)
    if obj.name in targets_coll.objects:
        targets_coll.objects.unlink(obj)


def drop_one(obj, support_set, anchors_coll, targets_coll, args, seed=0):
    if obj.type != "MESH":
        return (False, 0.0, 0, "non-mesh")

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    ignore = {obj}
    for ch in obj.children_recursive:
        ignore.add(ch)

    # Attempt A: bottom vertices
    samplesA = mesh_bottom_samples_world(obj, args.bottom_quantile, args.max_samples, seed=seed)
    if not samplesA:
        samplesA = []
    modeA = "bottom_vertices"

    def solve_with_samples(samples, mode_tag):
        if not samples:
            return (False, 0.0, 0, f"no-samples/{mode_tag}")

        bottom_y = min(p.y for p in samples)
        hits_by_obj = cast_hits_grouped(samples, bottom_y, support_set, ignore, args, depsgraph)
        total_hits = sum(len(v) for v in hits_by_obj.values())

        if total_hits < args.min_hits:
            return (False, 0.0, total_hits, f"low-hits/{mode_tag}")

        best_obj, best_y, best_n = pick_best_support(hits_by_obj, args.min_hits_per_support)
        if best_obj is None:
            return (False, 0.0, total_hits, f"no-strong-support/{mode_tag}")

        target_bottom_y = best_y + args.margin
        delta = target_bottom_y - bottom_y

        if abs(delta) <= args.eps:
            return (False, float(delta), total_hits, f"settled/{mode_tag}/on:{best_obj.name}(n{best_n})")

        obj.location.y += delta
        return (True, float(delta), total_hits, f"moved/{mode_tag}/on:{best_obj.name}(n{best_n})")

    moved, delta, nh, reason = solve_with_samples(samplesA, modeA)
    if (not moved) and reason.startswith("low-hits/"):
        # Retry B: footprint grid if bottom vertices failed on hits
        samplesB = footprint_samples_negy(obj, args.grid)
        moved, delta, nh, reason = solve_with_samples(samplesB, "footprint_retry")

    # Promote if settled
    if args.promote_to_anchors and (not moved) and reason.startswith("settled/"):
        promote_to_anchors(obj, anchors_coll, targets_coll)

    return moved, delta, nh, reason


def main():
    args = parse_args()

    in_path = Path(args.in_blend)
    out_path = Path(args.out_blend)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    bpy.ops.wm.open_mainfile(filepath=str(in_path))
    print("[SCENE] Opened:", in_path)

    anchors_coll = get_collection(args.anchors)
    targets_coll = get_collection(args.targets)

    anchors = [o for o in anchors_coll.all_objects if o.type == "MESH"]
    targets = [o for o in targets_coll.all_objects if o.type == "MESH"]

    if not anchors:
        raise RuntimeError("No mesh anchors found in anchors collection.")
    if not targets:
        raise RuntimeError("No mesh targets found in targets collection.")

    anchor_set = set(anchors)
    targets = [o for o in targets if o not in anchor_set]

    print(f"[INFO] Anchors (static supports): {len(anchors)}  collection={args.anchors}")
    print(f"[INFO] Targets (movable):        {len(targets)}  collection={args.targets}")
    print("[INFO] Down axis: -Y, Up axis: +Y")
    print(f"[INFO] min_hits={args.min_hits}, min_hits_per_support={args.min_hits_per_support}, margin={args.margin}")
    print(f"[INFO] multi-hit: max_ray_steps={args.max_ray_steps}, step_eps={args.step_eps}")
    print(f"[INFO] promote_to_anchors={args.promote_to_anchors}")

    moved_total = 0
    active_targets = list(targets)

    for p in range(max(1, args.passes)):
        active_targets.sort(key=current_bottom_y_bbox)

        support_set = set(anchors)
        moved_pass = 0

        for i, obj in enumerate(active_targets):
            moved, delta, nh, reason = drop_one(
                obj, support_set, anchors_coll, targets_coll, args, seed=1000 + p * 1000 + i
            )

            support_set.add(obj)

            if args.debug:
                tag = "MOVE" if moved else "SKIP"
                print(f"[{tag}] {obj.name:30s} dY={delta:+.6f} hits={nh:3d} {reason}")

            if moved:
                moved_pass += 1

        moved_total += moved_pass
        print(f"[PASS {p+1}] moved={moved_pass}")

        if moved_pass == 0:
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    print("[OUT] Saved:", out_path)
    print(f"[DONE] Total moved (counting passes): {moved_total}")


if __name__ == "__main__":
    main()
