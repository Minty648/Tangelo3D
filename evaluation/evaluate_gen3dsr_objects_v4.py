import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.optimize import linear_sum_assignment


# ============================================================
# Mesh utilities
# ============================================================

def ensure_mesh(obj):
    if isinstance(obj, trimesh.Trimesh):
        return obj

    if isinstance(obj, trimesh.Scene):
        meshes = [
            g for g in obj.geometry.values()
            if isinstance(g, trimesh.Trimesh)
        ]

        if not meshes:
            raise ValueError("No mesh geometry found.")

        return trimesh.util.concatenate(meshes)

    raise TypeError(f"Unsupported geometry type: {type(obj)}")


def blender_to_benchmark(mesh):
    """
    Convert your Blender camera-centred coordinates to the
    positive-Y / positive-Z benchmark convention.

        X' =  X
        Y' = -Y
        Z' = -Z
    """

    mesh = mesh.copy()

    T = np.eye(4)
    T[1, 1] = -1.0
    T[2, 2] = -1.0

    mesh.apply_transform(T)

    return mesh


# ============================================================
# General bbox helpers
# ============================================================

def bbox_iou(a, b):
    """
    Boxes = [xmin, ymin, xmax, ymax]
    """

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


def bbox_center(box):
    x1, y1, x2, y2 = box

    return np.array([
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0
    ])


# ============================================================
# Original pipeline masks
# ============================================================

def load_mask_geometry(mask_path):
    img = np.asarray(Image.open(mask_path))

    if img.ndim == 3:
        img = img[..., 0]

    mask = img > 0

    ys, xs = np.where(mask)

    if len(xs) == 0:
        raise ValueError(f"Empty mask: {mask_path}")

    bbox = np.array([
        float(xs.min()),
        float(ys.min()),
        float(xs.max()),
        float(ys.max())
    ])

    centroid = np.array([
        float(xs.mean()),
        float(ys.mean())
    ])

    h, w = mask.shape[:2]

    return {
        "bbox": bbox,
        "centroid": centroid,
        "width": w,
        "height": h,
        "area": int(mask.sum())
    }


# ============================================================
# GT extraction
# ============================================================

def gt_bbox_full_resolution(obj_data):
    """
    annotation bbox_2d_from_3d is ~648x484 coordinates.
    Convert to full 1296x968.
    """

    pts = np.asarray(
        obj_data["bbox_2d_from_3d"],
        dtype=float
    )

    box_half = np.array([
        pts[:, 0].min(),
        pts[:, 1].min(),
        pts[:, 0].max(),
        pts[:, 1].max()
    ])

    return box_half * 2.0


def gt_geometry_camera_benchmark(obj_data):
    corners = np.asarray(
        obj_data["bbox3d_camera"],
        dtype=float
    )

    if corners.shape != (3, 8):
        raise ValueError(
            f"Unexpected bbox3d_camera shape: {corners.shape}"
        )

    benchmark = corners.copy()

    benchmark[1] *= -1.0
    benchmark[2] *= -1.0

    center = np.mean(benchmark, axis=1)
    extents = np.ptp(benchmark, axis=1)

    return center, extents


# ============================================================
# Match original masks to GT
# ============================================================

def match_by_original_mask(pred_steps, gt_objects):
    """
    Use the ORIGINAL 2D segmentation masks for matching.

    This prevents incorrect 3D placement from influencing
    object correspondence.
    """

    n_pred = len(pred_steps)
    n_gt = len(gt_objects)

    cost = np.zeros((n_pred, n_gt), dtype=float)

    image_diag = np.sqrt(1296.0**2 + 968.0**2)

    for i, pred in enumerate(pred_steps):
        for j, gt in enumerate(gt_objects):

            iou = bbox_iou(
                pred["mask_bbox"],
                gt["bbox2d_full"]
            )

            centre_dist = np.linalg.norm(
                pred["mask_centroid"]
                - bbox_center(gt["bbox2d_full"])
            )

            centre_norm = centre_dist / image_diag

            # IoU is primary signal.
            # Centre distance helps when boxes overlap weakly.
            cost[i, j] = (
                (1.0 - iou)
                + 0.35 * centre_norm
            )

    rows, cols = linear_sum_assignment(cost)

    return rows, cols, cost


# ============================================================
# Error metrics
# ============================================================

def relative_error(pred, gt):
    if abs(gt) < 1e-9:
        return np.nan

    return abs(pred - gt) / abs(gt)


# ============================================================
# Step parser
# ============================================================

def extract_step_from_name(name):
    m = re.search(r"_s(\d\d)", name)

    if not m:
        raise ValueError(
            f"Could not determine step from filename: {name}"
        )

    return int(m.group(1))


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-root",
        required=True,
        help="Original pipeline run folder."
    )

    parser.add_argument(
        "--pred-dir",
        required=True,
        help="Folder containing separately exported prediction PLYs."
    )

    parser.add_argument(
        "--annotation",
        required=True,
        help="Gen3DSR annotation JSON."
    )

    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV output."
    )

    args = parser.parse_args()

    run_root = Path(args.run_root)
    pred_dir = Path(args.pred_dir)
    annotation_path = Path(args.annotation)

    # --------------------------------------------------------
    # GT
    # --------------------------------------------------------

    with open(annotation_path, "r") as f:
        annotation = json.load(f)

    gt_objects = []

    for key in sorted(
        annotation["obj_dict"].keys(),
        key=lambda x: int(x)
    ):
        data = annotation["obj_dict"][key]

        label = data.get(
            "label",
            ["unknown"]
        )[0]

        center, extents = (
            gt_geometry_camera_benchmark(data)
        )

        bbox2d_full = (
            gt_bbox_full_resolution(data)
        )

        gt_objects.append({
            "gt_id": key,
            "label": label,
            "center": center,
            "extents": extents,
            "bbox2d_full": bbox2d_full
        })

    print(f"\nFound {len(gt_objects)} GT objects.")

    for gt in gt_objects:
        print(
            f"  GT {gt['gt_id']}: "
            f"{gt['label']:<40} "
            f"box={np.round(gt['bbox2d_full'], 1)}"
        )

    # --------------------------------------------------------
    # Prediction files + original masks / pipeline steps
    # --------------------------------------------------------

    ply_files = sorted(pred_dir.glob("*.ply"))

    if not ply_files:
        raise FileNotFoundError(
            f"No PLY files found: {pred_dir}"
        )

    pred_file_by_step = {}

    for path in ply_files:

        step = extract_step_from_name(path.name)

        if step in pred_file_by_step:
            raise ValueError(
                f"Multiple prediction PLYs found for s{step:02d}: "
                f"{pred_file_by_step[step]} and {path}"
            )

        pred_file_by_step[step] = path

    print("\nPrediction PLYs:")

    for step in sorted(pred_file_by_step):
        print(
            f"  s{step:02d}: "
            f"{pred_file_by_step[step].name}"
        )

    pred_steps = []

    for step in sorted(pred_file_by_step):

        mask_path = (
            run_root
            / "manual"
            / f"s{step:02d}"
            / "selected_mask.png"
        )

        if not mask_path.exists():
            print(
                f"[WARN] Prediction s{step:02d} has no manual "
                f"selected_mask.png; it cannot be matched reliably "
                f"and will be skipped."
            )
            continue

        geom = load_mask_geometry(mask_path)

        pred_steps.append({
            "step": step,
            "mask_path": mask_path,
            "mask_bbox": geom["bbox"],
            "mask_centroid": geom["centroid"],
            "mask_area": geom["area"]
        })

    if not pred_steps:
        raise RuntimeError(
            "No prediction PLY had a corresponding manual selected mask."
        )

    pred_step_lookup = {
        p["step"]: p
        for p in pred_steps
    }

    print("\nOriginal segmentation masks:")

    for p in pred_steps:
        print(
            f"  s{p['step']:02d}: "
            f"bbox={np.round(p['mask_bbox'], 1)} "
            f"centre={np.round(p['mask_centroid'], 1)}"
        )

    # --------------------------------------------------------
    # Original 2D correspondence
    # --------------------------------------------------------

    rows, cols, cost = match_by_original_mask(
        pred_steps,
        gt_objects
    )

    step_to_gt = {}

    print("\n")
    print("=" * 100)
    print("ORIGINAL-MASK OBJECT MATCHING")
    print("=" * 100)

    for pi, gi in zip(rows, cols):

        pred = pred_steps[pi]
        gt = gt_objects[gi]

        iou = bbox_iou(
            pred["mask_bbox"],
            gt["bbox2d_full"]
        )

        centre_error = np.linalg.norm(
            pred["mask_centroid"]
            - bbox_center(gt["bbox2d_full"])
        )

        step_to_gt[pred["step"]] = gi

        print(
            f"\ns{pred['step']:02d}"
            f" -> GT {gt['gt_id']}: {gt['label']}"
        )

        print(
            f"  Original-mask bbox IoU: "
            f"{iou:.3f}"
        )

        print(
            f"  Original-mask centre error: "
            f"{centre_error:.1f} px"
        )

        print(
            f"  Mask bbox: "
            f"{np.round(pred['mask_bbox'], 1)}"
        )

        print(
            f"  GT bbox:   "
            f"{np.round(gt['bbox2d_full'], 1)}"
        )

    matched_pred_indices = set(rows.tolist())
    matched_gt_indices = set(cols.tolist())

    unmatched_pred_steps = [
        pred_steps[i]["step"]
        for i in range(len(pred_steps))
        if i not in matched_pred_indices
    ]

    unmatched_gt_indices = [
        i
        for i in range(len(gt_objects))
        if i not in matched_gt_indices
    ]

    if unmatched_pred_steps:
        print("\nUnmatched prediction steps:")
        for step in unmatched_pred_steps:
            print(
                f"  s{step:02d} "
                f"(extra prediction / no unique GT assignment)"
            )

    if unmatched_gt_indices:
        print("\nUnmatched GT objects:")
        for gi in unmatched_gt_indices:
            gt = gt_objects[gi]
            print(
                f"  GT {gt['gt_id']}: {gt['label']} "
                f"(no prediction assigned)"
            )

    # --------------------------------------------------------
    # Load exported meshes
    # --------------------------------------------------------

    meshes_by_step = {}

    for path in ply_files:

        step = extract_step_from_name(
            path.name
        )

        mesh = ensure_mesh(
            trimesh.load(
                path,
                process=False
            )
        )

        mesh = blender_to_benchmark(mesh)

        meshes_by_step[step] = {
            "name": path.stem,
            "mesh": mesh,
            "center": mesh.bounding_box.centroid,
            "extents": mesh.extents
        }

    # --------------------------------------------------------
    # Per-object geometry errors
    # --------------------------------------------------------

    results = []

    print("\n")
    print("=" * 100)
    print("PER-OBJECT 3D ERRORS")
    print("=" * 100)

    for step in sorted(step_to_gt):

        gi = step_to_gt[step]
        gt = gt_objects[gi]

        if step not in meshes_by_step:
            print(
                f"[WARN] Matched step s{step:02d} has no exported mesh; "
                f"skipping 3D metrics."
            )
            continue

        pred = meshes_by_step[step]

        pred_center = pred["center"]
        gt_center = gt["center"]

        pred_ext = pred["extents"]
        gt_ext = gt["extents"]

        xyz_error = (
            pred_center - gt_center
        )

        position_error = np.linalg.norm(
            xyz_error
        )

        signed_z_error = xyz_error[2]
        abs_z_error = abs(signed_z_error)

        x_size_err = relative_error(
            pred_ext[0],
            gt_ext[0]
        )

        y_size_err = relative_error(
            pred_ext[1],
            gt_ext[1]
        )

        z_size_err = relative_error(
            pred_ext[2],
            gt_ext[2]
        )

        pred_diag = np.linalg.norm(pred_ext)
        gt_diag = np.linalg.norm(gt_ext)

        diag_err = relative_error(
            pred_diag,
            gt_diag
        )

        mask_entry = pred_step_lookup[step]

        match_iou = bbox_iou(
            mask_entry["mask_bbox"],
            gt["bbox2d_full"]
        )

        result = {
            "step": f"s{step:02d}",
            "prediction": pred["name"],
            "gt_id": gt["gt_id"],
            "gt_label": gt["label"],

            "mask_match_iou": match_iou,

            "pred_x": pred_center[0],
            "pred_y": pred_center[1],
            "pred_z": pred_center[2],

            "gt_x": gt_center[0],
            "gt_y": gt_center[1],
            "gt_z": gt_center[2],

            "x_error_m": xyz_error[0],
            "y_error_m": xyz_error[1],
            "z_error_m_signed": signed_z_error,
            "z_error_m_abs": abs_z_error,

            "position_error_m": position_error,

            "pred_extent_x": pred_ext[0],
            "pred_extent_y": pred_ext[1],
            "pred_extent_z": pred_ext[2],

            "gt_extent_x": gt_ext[0],
            "gt_extent_y": gt_ext[1],
            "gt_extent_z": gt_ext[2],

            "extent_x_error_pct":
                100.0 * x_size_err,

            "extent_y_error_pct":
                100.0 * y_size_err,

            "extent_z_error_pct":
                100.0 * z_size_err,

            "bbox_diagonal_error_pct":
                100.0 * diag_err
        }

        results.append(result)

        print(
            f"\ns{step:02d}"
            f" -> GT {gt['gt_id']}: {gt['label']}"
        )

        print(
            f"  Mask matching IoU: "
            f"{match_iou:.3f}"
        )

        print(
            f"  Pred centre: "
            f"{np.round(pred_center, 3)}"
        )

        print(
            f"  GT centre:   "
            f"{np.round(gt_center, 3)}"
        )

        print(
            f"  X error: "
            f"{xyz_error[0]:+.3f} m"
        )

        print(
            f"  Y error: "
            f"{xyz_error[1]:+.3f} m"
        )

        print(
            f"  Z error: "
            f"{signed_z_error:+.3f} m"
        )

        print(
            f"  Position error: "
            f"{position_error:.3f} m"
        )

        print(
            f"  Pred extents: "
            f"{np.round(pred_ext, 3)}"
        )

        print(
            f"  GT extents:   "
            f"{np.round(gt_ext, 3)}"
        )

        print(
            f"  Size error X/Y/Z: "
            f"{100*x_size_err:.1f}% / "
            f"{100*y_size_err:.1f}% / "
            f"{100*z_size_err:.1f}%"
        )

        print(
            f"  BBox diagonal error: "
            f"{100*diag_err:.1f}%"
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    if not results:
        raise RuntimeError(
            "No matched prediction/GT pairs were available for 3D evaluation."
        )

    signed_z = np.asarray([
        r["z_error_m_signed"]
        for r in results
    ])

    abs_z = np.asarray([
        r["z_error_m_abs"]
        for r in results
    ])

    position = np.asarray([
        r["position_error_m"]
        for r in results
    ])

    diag = np.asarray([
        r["bbox_diagonal_error_pct"]
        for r in results
    ])

    match_ious = np.asarray([
        r["mask_match_iou"]
        for r in results
    ])

    print("\n")
    print("=" * 100)
    print("OBJECT-LEVEL SUMMARY")
    print("=" * 100)

    print(
        f"Mean signed Z error:          "
        f"{signed_z.mean():+.4f} m"
    )

    print(
        f"Median signed Z error:        "
        f"{np.median(signed_z):+.4f} m"
    )

    print(
        f"Std. dev. signed Z error:     "
        f"{signed_z.std():.4f} m"
    )

    print(
        f"Mean absolute Z error:        "
        f"{abs_z.mean():.4f} m"
    )

    print(
        f"Mean 3D position error:       "
        f"{position.mean():.4f} m"
    )

    print(
        f"Mean bbox diagonal error:     "
        f"{diag.mean():.2f}%"
    )

    print(
        f"Mean original-mask match IoU: "
        f"{match_ious.mean():.3f}"
    )

    print("\nInterpretation:")

    print(
        "  If signed Z errors are similar across objects, "
        "the pipeline probably has a systematic depth offset."
    )

    print(
        "  If Z errors vary strongly by object, the problem "
        "is more likely object-level localisation/depth."
    )

    print(
        "  If mask matching IoUs are high, correspondence "
        "between sXX and GT objects is trustworthy."
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    if args.csv:

        out_path = Path(args.csv)

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            out_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print(
            f"\nSaved CSV: {out_path}"
        )


if __name__ == "__main__":
    main()