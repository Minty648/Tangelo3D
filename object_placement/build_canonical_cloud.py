# build_canonical_cloud.py

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

import argparse
from pathlib import Path
import numpy as np

# Root directory where all model folders live
#BASE_DIR = Path(r"G:/Blender_renders")
FEATURES_SUBDIR = "features_dinov3"
CANONICAL_SUBDIR = "canonical"


def build_canonical_cloud(model_dir: Path, max_points: int | None = None):
    """
    Build a canonical 3D semantic feature cloud by concatenating all
    view_XXX_feat.npy and view_XXX_points_feat.npy files for a given model_dir.

    model_dir should be something like:
      <run_root>/blender/<model_name>
    """
    model_dir = Path(model_dir).resolve()
    feat_dir = model_dir / FEATURES_SUBDIR
    out_dir = model_dir / CANONICAL_SUBDIR

    # ------------------------------------------------------------------
    # 1) Collect all view_XXX_feat.npy files
    # ------------------------------------------------------------------
    all_npy = sorted(feat_dir.glob("view_*_feat.npy"))

    # Filter OUT *_points_feat.npy (we only want the feature maps here)
    feat_files = [f for f in all_npy if not f.name.endswith("_points_feat.npy")]

    if not feat_files:
        raise FileNotFoundError(f"No view_XXX_feat.npy files found in {feat_dir}")

    print("\n[DEBUG] Listing feature files and expected points files:")
    for f in feat_files:
        feat_name = f.name
        base = feat_name.replace("_feat.npy", "")
        expected_points = f"{base}_points_feat.npy"
        print(f"  feat: {feat_name}  -> base: {base}  -> points: {expected_points}")

    # ------------------------------------------------------------------
    # 2) Load (feat, points) pairs, mask invalid points, flatten
    # ------------------------------------------------------------------
    all_feats = []
    all_points = []
    total_views = 0

    for feat_path in feat_files:
        feat_name = feat_path.name
        base = feat_name.replace("_feat.npy", "")
        pts_name = f"{base}_points_feat.npy"
        pts_path = feat_dir / pts_name

        if not pts_path.exists():
            print(f"[WARN] Missing points file '{pts_path}', skipping this view.")
            continue

        feat_map = np.load(feat_path)  # Hf x Wf x C
        pts_map = np.load(pts_path)    # Hf x Wf x 3

        if feat_map.shape[:2] != pts_map.shape[:2]:
            print(f"[WARN] Shape mismatch for '{base}', skipping.")
            continue

        # ------------------------------
        # Mask out bogus 3D points
        # ------------------------------
        radii = np.linalg.norm(pts_map, axis=2)   # Hf x Wf
        mask = radii > 1e-3                       # keep only real geometry

        if mask.sum() == 0:
            print(f"[WARN] No valid 3D points in '{base}', skipping.")
            continue

        feat_valid = feat_map[mask]   # Nv x C
        pts_valid = pts_map[mask]     # Nv x 3

        all_feats.append(feat_valid)
        all_points.append(pts_valid)
        total_views += 1

        print(f"  Loaded {base}: feat {feat_map.shape} -> valid {feat_valid.shape}")

    if not all_feats or not all_points:
        raise RuntimeError("No valid feature/points pairs found.")

    # ------------------------------------------------------------------
    # 3) Concatenate all views
    # ------------------------------------------------------------------
    feats_cat = np.concatenate(all_feats, axis=0)
    points_cat = np.concatenate(all_points, axis=0)

    N_total = feats_cat.shape[0]
    print(f"\nTotal views used: {total_views}")
    print(f"Total points before subsampling: {N_total}")

    # Optional random subsampling
    if max_points is not None and N_total > max_points:
        print(f"Subsampling from {N_total} → {max_points} points...")
        idx = np.random.choice(N_total, size=max_points, replace=False)
        feats_cat = feats_cat[idx]
        points_cat = points_cat[idx]
        N_total = max_points

    print(f"Final canonical cloud size: {N_total} points, feature dim {feats_cat.shape[1]}")

    # ------------------------------------------------------------------
    # 4) Save canonical cloud
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    feats_path_out = out_dir / "canonical_feats.npy"
    points_path_out = out_dir / "canonical_points.npy"

    np.save(feats_path_out, feats_cat.astype(np.float32))
    np.save(points_path_out, points_cat.astype(np.float32))

    print("\nSaved canonical cloud:")
    print("  Features:", feats_path_out)
    print("  Points  :", points_path_out)


def main():
    parser = argparse.ArgumentParser(
        description="Build canonical 3D semantic feature cloud from per-view DINOv3 features."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to the model directory, e.g. <run_root>/blender/<model_name>",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional maximum number of points (random subsample).",
    )
    args = parser.parse_args()

    build_canonical_cloud(Path(args.model_dir), max_points=args.max_points)


if __name__ == "__main__":
    main()
