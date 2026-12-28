import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import open3d as o3d


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def ensure_mesh(obj):
    """
    Convert a trimesh.Scene or Trimesh into a single Trimesh.
    """
    if isinstance(obj, trimesh.Trimesh):
        return obj

    if isinstance(obj, trimesh.Scene):
        meshes = [
            geom for geom in obj.geometry.values()
            if isinstance(geom, trimesh.Trimesh)
        ]

        if not meshes:
            raise ValueError("No mesh geometry found.")

        return trimesh.util.concatenate(meshes)

    raise TypeError(f"Unsupported geometry type: {type(obj)}")


def print_bounds(name, mesh):
    bounds = mesh.bounds
    extents = mesh.extents
    center = mesh.bounding_box.centroid

    print(f"\n{name}")
    print(f"  vertices: {len(mesh.vertices):,}")
    print(f"  faces:    {len(mesh.faces):,}")
    print(f"  min:      {bounds[0]}")
    print(f"  max:      {bounds[1]}")
    print(f"  extents:  {extents}")
    print(f"  center:   {center}")


# ---------------------------------------------------------------------
# Blender -> Gen3DSR benchmark coordinate conversion
# ---------------------------------------------------------------------

def blender_to_benchmark(mesh):
    """
    Convert the camera-centred Blender coordinates produced by the
    pipeline into the coordinate convention of the Gen3DSR GT.

    x' =  x
    y' = -y
    z' = -z
    """

    mesh = mesh.copy()

    transform = np.eye(4)
    transform[1, 1] = -1.0
    transform[2, 2] = -1.0

    mesh.apply_transform(transform)

    return mesh


# ---------------------------------------------------------------------
# Gen3DSR / 3D-Fixer frustum clipping
# ---------------------------------------------------------------------

def compute_frustum_planes(K, h, w, near=0.1, far=5.0):
    coord = np.array([
        [0, 0],
        [w, 0],
        [0, h],
        [w, h],
        [0, 0],
        [w, 0],
        [0, h],
        [w, h],
    ])

    coord = np.concatenate(
        (coord, np.ones_like(coord)[..., [0]]),
        axis=-1
    ).astype(np.float32)

    depths = np.ones_like(coord[:, :1])
    depths[:4] = near
    depths[4:] = far

    corners = depths * (np.linalg.inv(K) @ coord.T).T

    planes = np.array([
        [0, 2, 4, 6],
        [1, 5, 3, 7],
        [0, 4, 1, 5],
        [2, 3, 6, 7],
    ])

    normals = np.cross(
        corners[planes[:, 0]] - corners[planes[:, 3]],
        corners[planes[:, 1]] - corners[planes[:, 2]]
    )

    return np.concatenate(
        [corners[planes[:, 0]], normals],
        axis=-1
    )


def clip_to_frustum(mesh, planes):
    clipped = mesh.copy()

    for point_normal in planes:
        clipped = clipped.slice_plane(
            point_normal[:3],
            point_normal[3:]
        )

    return clipped


# ---------------------------------------------------------------------
# Chamfer + F-score
# ---------------------------------------------------------------------

def sample_point_cloud(mesh, num_points):
    samples, _ = trimesh.sample.sample_surface(
        mesh,
        num_points
    )

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(samples)

    return cloud


def compute_metrics(
    gt,
    pred,
    num_points=100_000,
    thresholds=(0.1, 0.01, 0.001),
    eps=1e-6
):
    print(f"Sampling {num_points:,} GT points...")
    gt_points = sample_point_cloud(gt, num_points)

    print(f"Sampling {num_points:,} prediction points...")
    pred_points = sample_point_cloud(pred, num_points)

    print("Computing GT -> prediction distances...")
    dist_gt_pred = np.asarray(
        gt_points.compute_point_cloud_distance(pred_points)
    )

    print("Computing prediction -> GT distances...")
    dist_pred_gt = np.asarray(
        pred_points.compute_point_cloud_distance(gt_points)
    )

    metrics = {}

    metrics["Chamfer"] = (
        dist_gt_pred.mean()
        + dist_pred_gt.mean()
    ) / 2.0

    for t in thresholds:
        precision = 100.0 * np.mean(dist_pred_gt < t)
        recall = 100.0 * np.mean(dist_gt_pred < t)

        f1 = (
            2.0 * precision * recall
            / (precision + recall + eps)
        )

        metrics[f"Precision@{t}"] = precision
        metrics[f"Recall@{t}"] = recall
        metrics[f"F1@{t}"] = f1

    return metrics


def print_metrics(title, metrics):
    print("\n")
    print("=" * 60)
    print(title)
    print("=" * 60)

    print(
        f"Chamfer Distance: "
        f"{metrics['Chamfer']:.6f}"
    )

    for t in (0.1, 0.01, 0.001):
        print(f"\nThreshold: {t}")

        print(
            f"  Precision: "
            f"{metrics[f'Precision@{t}']:.3f}%"
        )

        print(
            f"  Recall:    "
            f"{metrics[f'Recall@{t}']:.3f}%"
        )

        print(
            f"  F-score:   "
            f"{metrics[f'F1@{t}']:.3f}%"
        )


# ---------------------------------------------------------------------
# Diagnostic depth alignment
# ---------------------------------------------------------------------

def align_prediction_z_to_gt(pred, gt):
    """
    DIAGNOSTIC ONLY.

    Translate prediction along Z so that its bounding-box centre
    has the same depth as the GT bounding-box centre.

    No X/Y translation.
    No rotation.
    No scale fitting.
    No ICP.
    """

    pred_center = pred.bounding_box.centroid
    gt_center = gt.bounding_box.centroid

    z_offset = gt_center[2] - pred_center[2]

    aligned = pred.copy()

    transform = np.eye(4)
    transform[2, 3] = z_offset

    aligned.apply_transform(transform)

    return aligned, z_offset


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pred",
        required=True,
        help="Your exported reconstructed scene PLY."
    )

    parser.add_argument(
        "--gt",
        required=True,
        help="Gen3DSR ground-truth sceneobjgt PLY."
    )

    parser.add_argument(
        "--annotation",
        required=True,
        help="Gen3DSR annotation JSON."
    )

    parser.add_argument(
        "--points",
        type=int,
        default=100_000,
        help="Number of surface samples per mesh."
    )

    args = parser.parse_args()

    pred_path = Path(args.pred)
    gt_path = Path(args.gt)
    annotation_path = Path(args.annotation)

    # -------------------------------------------------------------
    # Load meshes
    # -------------------------------------------------------------

    print("Loading GT...")
    gt = ensure_mesh(
        trimesh.load(gt_path, process=False)
    )

    print("Loading prediction...")
    pred_raw = ensure_mesh(
        trimesh.load(pred_path, process=False)
    )

    print_bounds("GT RAW", gt)
    print_bounds("PRED RAW", pred_raw)

    # -------------------------------------------------------------
    # Coordinate conversion
    # -------------------------------------------------------------

    print("\nApplying Blender -> benchmark axis conversion...")

    pred = blender_to_benchmark(pred_raw)

    print_bounds(
        "PRED AFTER AXIS CONVERSION",
        pred
    )

    # -------------------------------------------------------------
    # Load camera intrinsics
    # -------------------------------------------------------------

    with open(annotation_path, "r") as f:
        annotation = json.load(f)

    K = np.asarray(
        annotation["camera_intrinsics"],
        dtype=np.float64
    )

    print("\nCamera intrinsics:")
    print(K)

    # -------------------------------------------------------------
    # Frustum clipping
    # -------------------------------------------------------------

    print("\nClipping prediction to Gen3DSR frustum...")

    planes = compute_frustum_planes(
        K,
        h=968,
        w=1296,
        near=0.1,
        far=5.0
    )

    pred = clip_to_frustum(
        pred,
        planes
    )

    if len(pred.vertices) == 0:
        raise RuntimeError(
            "Prediction contains no vertices after frustum clipping."
        )

    print_bounds(
        "PRED AFTER FRUSTUM CLIP",
        pred
    )

    # =============================================================
    # 1. RAW END-TO-END SCORE
    # =============================================================

    print("\n\nCalculating RAW end-to-end metrics...")

    raw_metrics = compute_metrics(
        gt,
        pred,
        num_points=args.points
    )

    print_metrics(
        "RAW END-TO-END RESULTS",
        raw_metrics
    )

    # =============================================================
    # 2. DEPTH-ALIGNED DIAGNOSTIC
    # =============================================================

    print("\n\nCreating Z-aligned diagnostic prediction...")

    pred_z_aligned, z_offset = align_prediction_z_to_gt(
        pred,
        gt
    )

    print(
        f"\nDiagnostic Z translation applied: "
        f"{z_offset:.6f} m"
    )

    print_bounds(
        "PRED AFTER DIAGNOSTIC Z ALIGNMENT",
        pred_z_aligned
    )

    print(
        "\nCalculating DEPTH-ALIGNED diagnostic metrics..."
    )

    aligned_metrics = compute_metrics(
        gt,
        pred_z_aligned,
        num_points=args.points
    )

    print_metrics(
        "DEPTH-ALIGNED DIAGNOSTIC RESULTS",
        aligned_metrics
    )

    # =============================================================
    # Comparison
    # =============================================================

    raw_cd = raw_metrics["Chamfer"]
    aligned_cd = aligned_metrics["Chamfer"]

    raw_f = raw_metrics["F1@0.1"]
    aligned_f = aligned_metrics["F1@0.1"]

    cd_improvement = (
        (raw_cd - aligned_cd)
        / raw_cd
        * 100.0
        if raw_cd > 0
        else 0.0
    )

    f_improvement = aligned_f - raw_f

    print("\n")
    print("=" * 60)
    print("DIAGNOSTIC COMPARISON")
    print("=" * 60)

    print(
        f"Z offset applied:            "
        f"{z_offset:.6f} m"
    )

    print(
        f"Raw Chamfer:                 "
        f"{raw_cd:.6f}"
    )

    print(
        f"Depth-aligned Chamfer:       "
        f"{aligned_cd:.6f}"
    )

    print(
        f"Chamfer reduction:           "
        f"{cd_improvement:.2f}%"
    )

    print()

    print(
        f"Raw F-score @ 0.1 m:         "
        f"{raw_f:.3f}%"
    )

    print(
        f"Depth-aligned F-score @ 0.1: "
        f"{aligned_f:.3f}%"
    )

    print(
        f"F-score increase:            "
        f"{f_improvement:.3f} percentage points"
    )

    print("\nIMPORTANT:")
    print(
        "The RAW score is the end-to-end reconstruction result."
    )
    print(
        "The depth-aligned score is DIAGNOSTIC ONLY and should "
        "not replace the raw benchmark score."
    )


if __name__ == "__main__":
    main()