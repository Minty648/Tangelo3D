#!/usr/bin/env python3

"""
full_scene_localise_from_mask_metric_depth.py (BACKWARDS COMPATIBLE + generic metric-depth Sim(3))

Default path (UNCHANGED):
  DINO correspondences -> solvePnPRansac (+ refine) -> R_raw,t_raw (up to scale)
  Optional --depth-path -> scale estimate -> t_scaled

NEW optional path:
  If --use-metric-depth-sim3 and --metric-depth-path provided (or legacy DepthPro flags):
    - Lift matched 2D pixels into metric 3D using the supplied metric depth + K
    - Estimate similarity transform (s,R,t) aligning canonical 3D -> scene 3D
    - Save R_sim3, t_sim3, scale_sim3
    - Write sim3_metrics.json (inliers, mean/median/max error) for pipeline auto-selection.

Exports:
  Always saves raw DINO 2D↔3D correspondences:
    <out_dir>/dino_matches.json
"""
#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

import cv2
import torch
import torch.nn.functional as F

# Make package imports work when this script is run directly
THIS_DIR = Path(__file__).resolve().parent                 # .../object_placement/blender
PIPELINE_ROOT = THIS_DIR.parent                            # .../object_placement
PROJECT_ROOT = PIPELINE_ROOT.parent                        # repo root

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from object_placement.dino_lifting import load_dinov3_backbone, FEATURE_KEY, DEVICE

BASE_DIR = Path(r"G:/Blender_renders")


# ---------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------
def load_canonical_cloud(model_name: str, model_dir: str | Path | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load canonical cloud either from:
      - model_dir/canonical (NEW: run-root based pipeline)
      - else BASE_DIR/model_name/canonical (legacy fallback)
    """
    if model_dir is not None and str(model_dir).strip():
        model_dir_p = Path(model_dir).resolve()
    else:
        model_dir_p = (BASE_DIR / model_name).resolve()

    canon_dir = model_dir_p / "canonical"

    feats_path = canon_dir / "canonical_feats.npy"
    pts_path = canon_dir / "canonical_points.npy"

    if not feats_path.exists() or not pts_path.exists():
        raise FileNotFoundError(
            f"Canonical cloud files not found. Expected:\n{feats_path}\n{pts_path}"
        )

    canon_feats = np.load(feats_path).astype("float32")
    canon_points = np.load(pts_path).astype("float32")

    print("[CANON] Loaded canonical cloud from:", canon_dir)
    print("  Features:", canon_feats.shape)
    print("  Points  :", canon_points.shape)
    return canon_feats, canon_points



def load_image_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)




def load_binary_mask(path: Path, target_size: Tuple[int, int] | None = None) -> np.ndarray:
    m = Image.open(path).convert("L")
    if target_size is not None:
        W, H = target_size
        m = m.resize((W, H), resample=Image.NEAREST)
    m = np.array(m)
    return m > 0




def compute_bbox_from_mask(mask: np.ndarray, margin: int = 10) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        raise RuntimeError("Mask is empty - no foreground pixels.")


    h, w = mask.shape
    x0 = max(int(xs.min()) - margin, 0)
    y0 = max(int(ys.min()) - margin, 0)
    x1 = min(int(xs.max()) + margin + 1, w)
    y1 = min(int(ys.max()) + margin + 1, h)


    print(f"[MASK] BBox (x0, y0, x1, y1) = ({x0}, {y0}, {x1}, {y1})")
    return x0, y0, x1, y1




def save_pose_packet(
    out_dir: Path,
    K: np.ndarray,
    R_raw: np.ndarray,
    t_raw: np.ndarray,
    W: int,
    H: int,
    scene_image: Path,
    mask_image: Path,
    model_name: str,
    depth_path: str | None,
    scale: float | None = None,
    t_scaled: np.ndarray | None = None,
    sim3_scale: float | None = None,
    sim3_R: np.ndarray | None = None,
    sim3_t: np.ndarray | None = None,
    sim3_metric_depth_path: str | None = None,
    sim3_metric_depth_source: str | None = None,
) -> None:
    payload = {
        "model_name": model_name,
        "scene_image": str(scene_image),
        "mask_image": str(mask_image),
        "depth_path": str(depth_path) if depth_path is not None else None,
        "W": int(W),
        "H": int(H),
        "K": K.tolist(),
        "R_raw": R_raw.tolist(),
        "t_raw": t_raw.reshape(3).tolist(),
        "scale": float(scale) if scale is not None else None,
        "t_scaled": t_scaled.reshape(3).tolist() if t_scaled is not None else None,
        "opencv_to_blender_map": "x,y,z (cv) -> x,-y,-z (bl) for camera coords",
        "notes": "Pose is camera-space (OpenCV convention). t is up-to-scale unless scale is provided.",


        "R_sim3": sim3_R.tolist() if sim3_R is not None else None,
        "t_sim3": sim3_t.reshape(3).tolist() if sim3_t is not None else None,
        "scale_sim3": float(sim3_scale) if sim3_scale is not None else None,


        "sim3": {
            "enabled": sim3_R is not None and sim3_t is not None and sim3_scale is not None,
            "metric_depth_path": str(sim3_metric_depth_path) if sim3_metric_depth_path is not None else None,
            "metric_depth_source": sim3_metric_depth_source,
            "scale": float(sim3_scale) if sim3_scale is not None else None,
            "R": sim3_R.tolist() if sim3_R is not None else None,
            "t": sim3_t.reshape(3).tolist() if sim3_t is not None else None,
            "notes": "Similarity transform aligning canonical 3D -> scene 3D (metric) using supplied metric depth + K.",
        },
    }


    out_path = out_dir / "pose_packet.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OUT] Saved pose packet to {out_path}")




def save_matches_json(out_path: Path, imgpts: np.ndarray, objpts: np.ndarray) -> None:
    if imgpts.shape[0] != objpts.shape[0]:
        raise ValueError(f"imgpts and objpts length mismatch: {imgpts.shape} vs {objpts.shape}")


    matches = []
    for (u, v), (x, y, z) in zip(imgpts, objpts):
        matches.append({"uv": [float(u), float(v)], "X_mesh": [float(x), float(y), float(z)]})


    payload = {
        "n_matches": int(len(matches)),
        "matches": matches,
        "notes": "Scene pixels (uv) matched to canonical mesh points (X_mesh) via DINOv3 nearest-neighbour.",
    }


    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


    print(f"[OUT] Saved DINO matches JSON: {out_path} (N={len(matches)})")




# ---------------------------------------------------------------------
# DINO multi-scale features on ROI
# ---------------------------------------------------------------------
def _preprocess_for_dino(img_rgb: np.ndarray, image_size: int, device: torch.device):
    if img_rgb.dtype != np.float32:
        img = img_rgb.astype("float32") / 255.0
    else:
        img = img_rgb


    img_chw = np.transpose(img, (2, 0, 1))
    img_t = torch.from_numpy(img_chw).unsqueeze(0)


    img_t = F.interpolate(img_t, size=(image_size, image_size), mode="bilinear", align_corners=False).to(device)


    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    return (img_t - mean) / std




def extract_ms_features_on_roi(
    img_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int],
    image_sizes: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    H_img, W_img, _ = img_rgb.shape
    x0, y0, x1, y1 = bbox
    roi = img_rgb[y0:y1, x0:x1, :]
    H_roi, W_roi, _ = roi.shape


    print(f"[MS] ROI size: {W_roi} x {H_roi} (from {W_img} x {H_img})")


    device = DEVICE if DEVICE is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_dinov3_backbone().to(device)
    model.eval()


    all_feats = []
    all_uv = []


    for size in image_sizes:
        print(f"[MS] Processing scale {size}...")
        img_t = _preprocess_for_dino(roi, size, device)
        with torch.no_grad():
            out = model.forward_features(img_t)


        if not isinstance(out, dict) or FEATURE_KEY not in out:
            raise RuntimeError(f"DINO backbone output missing FEATURE_KEY='{FEATURE_KEY}'. Keys={list(out.keys()) if isinstance(out, dict) else type(out)}")


        tokens = out[FEATURE_KEY]  # 1 x N x C
        B, N, C = tokens.shape
        assert B == 1


        hw = int(np.sqrt(N))
        assert hw * hw == N, f"Patch tokens not a square grid (N={N})"
        Hf, Wf = hw, hw


        feat_map = tokens.reshape(1, Hf, Wf, C).squeeze(0).cpu().numpy().astype("float32")


        u_coords = np.zeros((Hf, Wf), dtype=np.float32)
        v_coords = np.zeros((Hf, Wf), dtype=np.float32)


        for i in range(Hf):
            for j in range(Wf):
                u_norm = (j + 0.5) / Wf
                v_norm = (i + 0.5) / Hf
                u_coords[i, j] = x0 + u_norm * W_roi
                v_coords[i, j] = y0 + v_norm * H_roi


        feats_flat = feat_map.reshape(-1, C)
        uv_flat = np.stack([u_coords, v_coords], axis=-1).reshape(-1, 2)


        print(f"[MS]   feat_map: {feat_map.shape} -> flat: {feats_flat.shape}")
        print(f"[MS]   uv_map  : {u_coords.shape} -> flat: {uv_flat.shape}")


        all_feats.append(feats_flat)
        all_uv.append(uv_flat)


    feats_all = np.concatenate(all_feats, axis=0).astype("float32")
    uv_all = np.concatenate(all_uv, axis=0).astype("float32")


    print("[MS] Combined multi-scale features:")
    print("  Feats:", feats_all.shape)
    print("  UV   :", uv_all.shape)
    return feats_all, uv_all




# ---------------------------------------------------------------------
# Feature selection, correspondences, PnP
# ---------------------------------------------------------------------
def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x / norms




def filter_features_by_mask(uv: np.ndarray, mask: np.ndarray, min_points: int) -> np.ndarray:
    H, W = mask.shape
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)


    fg = mask[v, u]
    keep = np.where(fg)[0]


    print(f"[MASK] Features on mask: {keep.size} / {uv.shape[0]}")
    if keep.size < min_points:
        print(f"[WARN] Only {keep.size} features lie on mask (min required {min_points}). Might be unstable.")
    return keep




def build_correspondences(
    canon_feats: np.ndarray,
    canon_points: np.ndarray,
    scene_feats: np.ndarray,
    scene_uv: np.ndarray,
    max_matches: int = 5000,
    dist_threshold: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    print("[CORR] Building 2D-3D correspondences...")
    canon_feats_n = l2_normalize_rows(canon_feats)
    scene_feats_n = l2_normalize_rows(scene_feats)


    Nc = canon_feats_n.shape[0]
    Ns = scene_feats_n.shape[0]
    print(f"[CORR] Canonical feats: {Nc}, Scene feats: {Ns}")


    batch_size = 1024
    best_idx = np.empty(Ns, dtype=np.int32)
    best_dist = np.full(Ns, np.inf, dtype=np.float32)


    for start in range(0, Ns, batch_size):
        end = min(start + batch_size, Ns)
        sf = scene_feats_n[start:end]


        dot = sf @ canon_feats_n.T
        nn_idx = np.argmax(dot, axis=1)
        nn_sim = dot[np.arange(dot.shape[0]), nn_idx]


        nn_dist2 = 2.0 - 2.0 * nn_sim
        nn_dist = np.sqrt(np.maximum(nn_dist2, 0.0))


        best_idx[start:end] = nn_idx
        best_dist[start:end] = nn_dist


    if dist_threshold is not None:
        m = best_dist <= dist_threshold
        print(f"[CORR] Threshold {dist_threshold}: kept {m.sum()} of {Ns} matches")
    else:
        m = np.ones_like(best_dist, dtype=bool)


    valid_idx = np.where(m)[0]
    if valid_idx.size == 0:
        raise RuntimeError("[CORR] No correspondences passed the threshold.")


    sorted_valid = valid_idx[np.argsort(best_dist[valid_idx])]
    if max_matches is not None and sorted_valid.size > max_matches:
        sorted_valid = sorted_valid[:max_matches]


    print(f"[CORR] Final correspondences used: {sorted_valid.size}")
    imgpts = scene_uv[sorted_valid]
    objpts = canon_points[best_idx[sorted_valid]]
    return imgpts, objpts




def run_pnp(
    image_points: np.ndarray,
    object_points: np.ndarray,
    K: np.ndarray,
    min_inliers: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if image_points.shape[0] < min_inliers:
        raise RuntimeError(f"[PnP] Not enough points for PnP (have {image_points.shape[0]}, need >= {min_inliers})")


    object_points = object_points.astype(np.float64)
    image_points = image_points.astype(np.float64)
    K = K.astype(np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)


    print("[PnP] Running solvePnPRansac...")
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        K,
        dist_coeffs,
        reprojectionError=50.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_EPNP,
    )


    if not success:
        raise RuntimeError("[PnP] solvePnPRansac failed to find a solution.")


    num_in = int(inliers.size) if inliers is not None else 0
    print(f"[PnP] Initial PnP: inliers = {num_in}")


    if inliers is not None and num_in >= min_inliers:
        obj_in = object_points[inliers[:, 0]]
        img_in = image_points[inliers[:, 0]]
        print("[PnP] Refining with solvePnPRefineLM...")
        rvec, tvec = cv2.solvePnPRefineLM(obj_in, img_in, K, dist_coeffs, rvec, tvec)
    else:
        obj_in = object_points
        img_in = image_points


    R, _ = cv2.Rodrigues(rvec)


    print("[PnP] Pose estimate (up to scale):")
    print("  t =", tvec.ravel())


    Xc = (R @ obj_in.T) + tvec
    X, Y, Z = Xc[0, :], Xc[1, :], Xc[2, :]
    eps = 1e-8
    Z_safe = np.where(np.abs(Z) < eps, eps, Z)


    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u_proj = fx * (X / Z_safe) + cx
    v_proj = fy * (Y / Z_safe) + cy
    proj_in = np.stack([u_proj, v_proj], axis=-1)


    diff = proj_in - img_in
    err = np.linalg.norm(diff, axis=1)


    print("[PnP] Reprojection error (inliers):")
    print(f"  mean   = {err.mean():.2f} px")
    print(f"  median = {np.median(err):.2f} px")
    print(f"  max    = {err.max():.2f} px")


    return R, tvec, img_in, proj_in, obj_in




def visualise_correspondences(scene_img_path: Path, img_points: np.ndarray, proj_points: np.ndarray, out_path: Path) -> None:
    img = cv2.imread(str(scene_img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {scene_img_path}")


    for (u_obs, v_obs), (u_rep, v_rep) in zip(img_points, proj_points):
        cv2.circle(img, (int(round(u_obs)), int(round(v_obs))), 4, (0, 255, 0), -1)
        cv2.circle(img, (int(round(u_rep)), int(round(v_rep))), 4, (0, 0, 255), -1)
        cv2.line(img, (int(round(u_obs)), int(round(v_obs))), (int(round(u_rep)), int(round(v_rep))), (255, 0, 0), 1)


    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"[VIS] Saved PnP overlay to: {out_path}")




# ---------------------------------------------------------------------
# Depth utilities (legacy scale-from-depth)
# ---------------------------------------------------------------------
def load_depth_map(depth_path: Path, target_size: Tuple[int, int]) -> np.ndarray:
    if depth_path.suffix.lower() == ".npy":
        depth = np.load(depth_path).astype("float32")
    else:
        dimg = Image.open(depth_path).convert("F")
        depth = np.array(dimg, dtype="float32")


    H, W = target_size
    if depth.shape != (H, W):
        print(f"[DEPTH] Resizing depth from {depth.shape[::-1]} to {(W, H)}")
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)


    return depth




def estimate_scale_from_depth(
    R: np.ndarray,
    t: np.ndarray,
    obj_in: np.ndarray,
    img_in: np.ndarray,
    depth: np.ndarray,
    min_samples: int = 10,
) -> float | None:
    H, W = depth.shape
    Xc = (R @ obj_in.T) + t
    Z_pnp = Xc[2, :]


    u = np.clip(np.round(img_in[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(img_in[:, 1]).astype(int), 0, H - 1)
    depth_samples = depth[v, u]


    valid = (depth_samples > 0) & (Z_pnp > 1e-3)
    if valid.sum() < min_samples:
        print(f"[SCALE] Not enough valid depth samples ({valid.sum()} < {min_samples}).")
        return None


    ratios = depth_samples[valid] / Z_pnp[valid]
    scale = float(np.median(ratios))
    print(f"[SCALE] Estimated global scale (median depth ratio): {scale:.4f}")
    return scale




# ---------------------------------------------------------------------
# Metric-depth lifting + Sim(3)
# ---------------------------------------------------------------------
def lift_pixels_to_camera_3d(uv: np.ndarray, depth: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth.shape
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    u = np.clip(u, 0, W - 1)
    v = np.clip(v, 0, H - 1)


    Z = depth[v, u].astype(np.float64)
    valid = np.isfinite(Z) & (Z > 1e-6)


    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])


    X = (u.astype(np.float64) - cx) * Z / fx
    Y = (v.astype(np.float64) - cy) * Z / fy


    X_cam = np.stack([X, Y, Z], axis=1)
    return X_cam, valid




def umeyama_similarity(X: np.ndarray, Y: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    assert X.shape == Y.shape and X.shape[1] == 3
    n = X.shape[0]
    if n < 3:
        raise RuntimeError("Need at least 3 points for Sim(3) alignment.")


    muX = X.mean(axis=0)
    muY = Y.mean(axis=0)
    Xc = X - muX
    Yc = Y - muY


    cov = (Yc.T @ Xc) / n
    U, D, Vt = np.linalg.svd(cov)


    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1


    R = U @ S @ Vt


    if with_scale:
        varX = (Xc ** 2).sum() / n
        s = float(np.trace(np.diag(D) @ S) / (varX + 1e-12))
    else:
        s = 1.0


    t = muY - s * (R @ muX)
    return s, R, t




def ransac_sim3(
    X: np.ndarray,
    Y: np.ndarray,
    iters: int = 2000,
    thresh: float = 0.05,
    min_inliers: int = 30,
):
    n = X.shape[0]
    if n < 10:
        raise RuntimeError("Not enough points for RANSAC Sim(3).")


    best_in = 0
    best = None
    rng = np.random.default_rng(0)


    for _ in range(iters):
        idx = rng.choice(n, size=4, replace=False)
        try:
            s, R, t = umeyama_similarity(X[idx], Y[idx], with_scale=True)
        except Exception:
            continue


        Yhat = (s * (R @ X.T)).T + t[None, :]
        err = np.linalg.norm(Yhat - Y, axis=1)
        inliers = err < thresh
        nin = int(inliers.sum())


        if nin > best_in:
            best_in = nin
            best = (s, R, t, inliers)


    if best is None or best_in < min_inliers:
        raise RuntimeError(f"RANSAC Sim(3) failed: best_inliers={best_in} (<{min_inliers}).")


    s, R, t, inliers = best


    # Refit on inliers
    s, R, t = umeyama_similarity(X[inliers], Y[inliers], with_scale=True)


    Yhat = (s * (R @ X.T)).T + t[None, :]
    err = np.linalg.norm(Yhat - Y, axis=1)


    in_err = err[inliers]
    mean_err = float(in_err.mean()) if in_err.size else float("inf")
    med_err = float(np.median(in_err)) if in_err.size else float("inf")
    max_err = float(in_err.max()) if in_err.size else float("inf")


    print(f"[SIM3] RANSAC inliers: {int(inliers.sum())}/{n} (thresh={thresh} m)")
    print(f"[SIM3] Error (m): mean={mean_err:.4f}, median={med_err:.4f}, max={max_err:.4f}")
    print(f"[SIM3] scale={s:.6f}")


    metrics = {
        "n_total": int(n),
        "n_inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.sum() / max(n, 1)),
        "thresh_m": float(thresh),
        "mean_err_m": mean_err,
        "median_err_m": med_err,
        "max_err_m": max_err,
        "scale": float(s),
    }


    return s, R, t, inliers, metrics




# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Localise canonical object in scene using mask + DINO + pose estimation.")
    parser.add_argument("model_name", help="Model folder name under BASE_DIR (e.g. Toy_Helicopter_rerun8)")
    parser.add_argument("scene_image", help="Path to full-resolution scene RGB image (jpg/png).")
    parser.add_argument("mask_image", help="Path to binary mask image for the object (same size as scene).")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to store outputs.")
    parser.add_argument(
    "--model-dir",
    type=str,
    default="",
    help="Optional: path to this run's model directory (contains canonical/, features_dinov3/, etc). If set, canonical is loaded from here instead of BASE_DIR/model_name.",
)
    parser.add_argument("--image-sizes", type=int, nargs="+", default=[256, 512, 896], help="Multi-scale input sizes for DINO backbone.")


    # Camera intrinsics options
    parser.add_argument("--cam-file", type=str, default=None, help="Optional npz containing 'K'. If provided, overrides fx/fy/cx/cy.")
    parser.add_argument("--fx", type=float, default=1422.22212)
    parser.add_argument("--fy", type=float, default=2133.33334)
    parser.add_argument("--cx", type=float, default=512.0)
    parser.add_argument("--cy", type=float, default=512.0)


    parser.add_argument("--max-matches", type=int, default=5000)
    parser.add_argument("--dist-threshold", type=float, default=None)
    parser.add_argument("--min-pnp-points", type=int, default=20)
    parser.add_argument("--bbox-margin", type=int, default=10)


    # Legacy depth scaling
    parser.add_argument("--depth-path", type=str, default=None, help="Optional depth map used for scale-from-depth on PnP (legacy path).")


    # Generic metric depth + Sim(3).
    # The legacy DepthPro flags are retained so existing pipeline calls keep working.
    parser.add_argument("--use-metric-depth-sim3", action="store_true", help="Use a supplied metric depth map for 3D-3D Sim(3) alignment.")
    parser.add_argument("--metric-depth-path", type=str, default=None, help="Path to metric depth .npy aligned to the scene image (DepthPro, GT oracle, etc.).")
    parser.add_argument("--metric-depth-source", type=str, default="unspecified", choices=["unspecified", "depthpro", "gt"], help="Label recorded in outputs for experimental traceability.")
    parser.add_argument("--use-depthpro-sim3", action="store_true", help="LEGACY alias for --use-metric-depth-sim3.")
    parser.add_argument("--depthpro-path", type=str, default=None, help="LEGACY alias for --metric-depth-path.")
    parser.add_argument("--sim3-thresh-m", type=float, default=0.05, help="RANSAC inlier threshold in metres (default 0.05m).")
    parser.add_argument("--sim3-iters", type=int, default=2000, help="RANSAC iterations for Sim(3).")


    args = parser.parse_args()


    model_name = args.model_name
    scene_img_path = Path(args.scene_image).resolve()
    mask_img_path = Path(args.mask_image).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)


    print("=== full_scene_localise_from_mask.py START ===")
    print("[INFO] Model name :", model_name)
    print("[INFO] Scene image:", scene_img_path)
    print("[INFO] Mask image :", mask_img_path)
    print("[INFO] Out dir    :", out_dir)


    # 1) Load canonical cloud
    canon_feats, canon_points = load_canonical_cloud(model_name, model_dir=args.model_dir)


    # 2) Load scene image + mask
    scene_rgb = load_image_rgb(scene_img_path)
    H, W, _ = scene_rgb.shape
    print(f"[SCENE] Image size: {W} x {H}")
    mask = load_binary_mask(mask_img_path, target_size=(W, H))


    # 3) Bounding box from mask
    bbox = compute_bbox_from_mask(mask, margin=args.bbox_margin)


    # 4) Multi-scale DINO features on ROI
    scene_feats, scene_uv = extract_ms_features_on_roi(scene_rgb, bbox, image_sizes=args.image_sizes)


    # 5) Filter features to stay on mask
    kept_idx = filter_features_by_mask(scene_uv, mask, min_points=args.min_pnp_points)
    if kept_idx.size == 0:
        raise RuntimeError("[MAIN] No features survived mask filtering.")
    scene_feats_fg = scene_feats[kept_idx]
    scene_uv_fg = scene_uv[kept_idx]


    # 6) Build correspondences
    imgpts, objpts = build_correspondences(
        canon_feats=canon_feats,
        canon_points=canon_points,
        scene_feats=scene_feats_fg,
        scene_uv=scene_uv_fg,
        max_matches=args.max_matches,
        dist_threshold=args.dist_threshold,
    )


    print("[MAIN] Estimation will use:")
    print("  image points:", imgpts.shape)
    print("  object points:", objpts.shape)


    save_matches_json(out_dir / "dino_matches.json", imgpts, objpts)


    # 7) Intrinsics
    if args.cam_file is not None:
        cam_path = Path(args.cam_file).resolve()
        cam_data = np.load(cam_path)


        if "K" not in cam_data:
            raise KeyError(f"[MAIN] cam-file {cam_path} does not contain key 'K'. Keys: {list(cam_data.keys())}")


        K = cam_data["K"].astype(np.float64)


        def _get_int_key(keys):
            for k in keys:
                if k in cam_data:
                    v = cam_data[k]
                    try:
                        return int(v) if np.isscalar(v) else int(np.array(v).reshape(-1)[0])
                    except Exception:
                        pass
            return None


        W_cam = _get_int_key(["W", "width", "image_width", "render_W", "render_width"])
        H_cam = _get_int_key(["H", "height", "image_height", "render_H", "render_height"])


        if W_cam is None or H_cam is None:
            W_cam, H_cam = 1024, 1024
            print(f"[K] WARNING: cam-file has no W/H metadata; assuming {(W_cam, H_cam)} for K scaling.")


        sx = W / float(W_cam)
        sy = H / float(H_cam)


        K_before = K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] *= sx
        K[1, 2] *= sy


        print(f"[MAIN] Loaded K from cam file: {cam_path}")
        print(f"[K] Scaled intrinsics from {(W_cam, H_cam)} -> {(W, H)}  (sx={sx:.6f}, sy={sy:.6f})")
        print("[K] Before:\n", K_before)
        print("[K] After:\n", K)
    else:
        K = np.array(
            [[args.fx, 0.0, args.cx], [0.0, args.fy, args.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        print("[MAIN] Using manual intrinsics.")
        print("[K] Manual:\n", K)


    print("Intrinsic matrix K (final) =\n", K)


    # ------------------------------------------------------------
    # Sim(3) metric path (optional)
    # ------------------------------------------------------------
    sim3_scale = None
    sim3_R = None
    sim3_t = None

    # New generic flags take precedence. Legacy DepthPro flags remain supported.
    use_metric_depth_sim3 = args.use_metric_depth_sim3 or args.use_depthpro_sim3
    metric_depth_arg = args.metric_depth_path if args.metric_depth_path is not None else args.depthpro_path
    metric_depth_source = args.metric_depth_source
    if metric_depth_source == "unspecified" and args.depthpro_path is not None and args.metric_depth_path is None:
        metric_depth_source = "depthpro"

    metric_depth_path = None
    if use_metric_depth_sim3:
        if metric_depth_arg is None:
            raise RuntimeError(
                "Metric-depth Sim(3) requires --metric-depth-path (or legacy --depthpro-path)."
            )
        metric_depth_path = Path(metric_depth_arg).resolve()
        if not metric_depth_path.exists():
            raise FileNotFoundError(metric_depth_path)

        depth_metric = np.load(metric_depth_path).astype("float32")
        if depth_metric.shape != (H, W):
            print(f"[METRIC-DEPTH] Resizing depth from {depth_metric.shape[::-1]} to {(W, H)}")
            # NaNs in GT maps should not be linearly blended into valid pixels.
            # Resize values and validity separately, then restore invalid locations.
            valid_src = np.isfinite(depth_metric) & (depth_metric > 1e-6)
            values_src = np.where(valid_src, depth_metric, 0.0).astype(np.float32)
            values_dst = cv2.resize(values_src, (W, H), interpolation=cv2.INTER_LINEAR)
            weights_dst = cv2.resize(valid_src.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            depth_metric = np.full((H, W), np.nan, dtype=np.float32)
            good = weights_dst > 0.999
            depth_metric[good] = values_dst[good] / np.maximum(weights_dst[good], 1e-8)

        scene3d, valid = lift_pixels_to_camera_3d(imgpts, depth_metric, K)
        obj3d = objpts.astype(np.float64)

        scene3d = scene3d[valid]
        obj3d = obj3d[valid]
        print(
            f"[METRIC-DEPTH] source={metric_depth_source} valid lifted points: "
            f"{scene3d.shape[0]}/{imgpts.shape[0]}"
        )

        if scene3d.shape[0] < 10:
            raise RuntimeError("[METRIC-DEPTH] Not enough valid metric depth points to run Sim(3).")

        sim3_scale, sim3_R, sim3_t, inliers, metrics = ransac_sim3(
            X=obj3d,
            Y=scene3d,
            iters=args.sim3_iters,
            thresh=args.sim3_thresh_m,
            min_inliers=max(30, int(0.1 * scene3d.shape[0])),
        )

        metrics["metric_depth_source"] = metric_depth_source
        metrics["metric_depth_path"] = str(metric_depth_path)
        metrics["n_metric_depth_valid_matches"] = int(scene3d.shape[0])
        metrics["n_matches_before_depth_filter"] = int(imgpts.shape[0])

        np.save(out_dir / "scale_sim3.npy", np.array(sim3_scale, dtype="float32"))
        np.save(out_dir / "R_sim3.npy", sim3_R.astype("float32"))
        np.save(out_dir / "t_sim3.npy", sim3_t.astype("float32"))

        sim3_metrics_path = out_dir / "sim3_metrics.json"
        with open(sim3_metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[OUT] Saved Sim(3) metrics to {sim3_metrics_path}")

        print(
            f"[OUT] Saved Sim(3) pose to {out_dir/'R_sim3.npy'}, "
            f"{out_dir/'t_sim3.npy'} and {out_dir/'scale_sim3.npy'}"
        )
        print("[METRIC-DEPTH] Also running legacy PnP for comparison (does not affect Sim(3) outputs).")

    # ------------------------------------------------------------
    # Legacy PnP (always runs)
    # ------------------------------------------------------------
    R_raw, t_raw, img_in, proj_in, obj_in = run_pnp(imgpts, objpts, K)


    np.save(out_dir / "R_raw.npy", R_raw.astype("float32"))
    np.save(out_dir / "t_raw.npy", t_raw.astype("float32"))
    print(f"[OUT] Saved raw pose to {out_dir/'R_raw.npy'} and {out_dir/'t_raw.npy'}")


    save_pose_packet(
        out_dir=out_dir,
        K=K,
        R_raw=R_raw,
        t_raw=t_raw,
        W=W,
        H=H,
        scene_image=scene_img_path,
        mask_image=mask_img_path,
        model_name=model_name,
        depth_path=args.depth_path,
        scale=None,
        t_scaled=None,
        sim3_scale=sim3_scale,
        sim3_R=sim3_R,
        sim3_t=sim3_t,
        sim3_metric_depth_path=str(metric_depth_path) if metric_depth_path is not None else None,
        sim3_metric_depth_source=metric_depth_source if use_metric_depth_sim3 else None,
    )


    # Optional legacy depth scaling
    scale = None
    t_scaled = None
    if args.depth_path is not None:
        depth_path = Path(args.depth_path).resolve()
        print(f"[MAIN] Using depth map: {depth_path}")
        depth = load_depth_map(depth_path, target_size=(H, W))
        scale = estimate_scale_from_depth(R_raw, t_raw, obj_in, img_in, depth)


        if scale is not None:
            t_scaled = t_raw * scale
            np.save(out_dir / "scale.npy", np.array(scale, dtype="float32"))
            np.save(out_dir / "R_scaled.npy", R_raw.astype("float32"))
            np.save(out_dir / "t_scaled.npy", t_scaled.astype("float32"))
            print(f"[OUT] Saved scaled pose to {out_dir/'R_scaled.npy'}, {out_dir/'t_scaled.npy'} and scale to {out_dir/'scale.npy'}")


            save_pose_packet(
                out_dir=out_dir,
                K=K,
                R_raw=R_raw,
                t_raw=t_raw,
                W=W,
                H=H,
                scene_image=scene_img_path,
                mask_image=mask_img_path,
                model_name=model_name,
                depth_path=args.depth_path,
                scale=scale,
                t_scaled=t_scaled,
                sim3_scale=sim3_scale,
                sim3_R=sim3_R,
                sim3_t=sim3_t,
                sim3_metric_depth_path=str(metric_depth_path) if metric_depth_path is not None else None,
                sim3_metric_depth_source=metric_depth_source if use_metric_depth_sim3 else None,
            )
        else:
            print("[MAIN] Scale estimation failed; only raw pose saved.")
    else:
        print("[MAIN] No --depth-path provided; only raw pose saved (legacy path).")


    overlay_path = out_dir / "pnp_overlay_full_scene.png"
    visualise_correspondences(scene_img_path, img_in, proj_in, overlay_path)


    print("=== full_scene_localise_from_mask.py END ===")




if __name__ == "__main__":
    main()