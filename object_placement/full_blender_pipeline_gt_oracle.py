#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import hashlib  

THIS_DIR = Path(__file__).resolve().parent              
PROJECT_ROOT = THIS_DIR.parent                         
BLENDER_DIR = THIS_DIR / "blender"
DEPTH_SCRIPTS_DIR = THIS_DIR / "depth_scripts"

# Making package-style imports work when this file is run directly. Adding the repo root to known folders.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



# ---------- DepthPro repo + checkpoint ----------
#DEPTHPRO_ROOT = Path(r"D:/Object Removal Pipeline/DepthPro-Windows-GPU")
#DEPTHPRO_CKPT = Path(r"D:/Image_to_3d/checkpoints/depth_pro.pt")

def load_local_config() -> dict:
    cfg_path = PROJECT_ROOT / "config" / "local.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


_cfg = load_local_config()
_depth_cfg = _cfg.get("depthpro", {}) or {}

DEPTHPRO_ROOT = Path(str(_depth_cfg.get("root", "DepthPro-Windows-GPU"))).expanduser()
if not DEPTHPRO_ROOT.is_absolute():
    DEPTHPRO_ROOT = (PROJECT_ROOT / DEPTHPRO_ROOT).resolve()

DEPTHPRO_CKPT = Path(str(_depth_cfg.get("checkpoint", "checkpoints/depth_pro.pt"))).expanduser()
if not DEPTHPRO_CKPT.is_absolute():
    DEPTHPRO_CKPT = (PROJECT_ROOT / DEPTHPRO_CKPT).resolve()



# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Small Helpers
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Wrapper function around subprocess.run. Used to centralise the launch of all of the external scripts 
def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print("\n[RUN]", " ".join(str(c) for c in cmd))
    #Executhing the external script and returns the result object
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {' '.join(str(c) for c in cmd)}")
    
#Used for uniquely identifying GLB and checking whether it has changed
def sha256_file(path: Path) -> str:
    """SHA256 of a file (used to detect GLB changes and prevent stale canonical cache)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#  Blender renders
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

#Launches Blender in headless mode to render multiple views of the GLB model, and saves camera and geometry data per view.
def run_blender_render(
    blender_exe: Path,
    model_glb: Path,
    model_dir: Path,
    num_views: int,
) -> None:
    script = BLENDER_DIR / "blender_render.py"
    if not script.exists():
        raise FileNotFoundError(f"Cannot find blender_render.py at {script}")
    if not model_glb.exists():
        raise FileNotFoundError(f"Model GLB not found: {model_glb}")

    cmd = [
        str(blender_exe),
        "-b",
        "-P",
        str(script),
        "--",
        str(model_glb),
        str(model_dir),
        str(num_views),
    ]
    run(cmd)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#  EXR → dataset
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Loads the EXR and extracts RGB, depth and position
def run_exr_to_dataset(render_dir: Path, dataset_dir: Path) -> None:
    from object_placement.exr_dataset import process_exr_to_numpy

    exrs = sorted(render_dir.glob("view_*.exr"))
    if not exrs:
        raise FileNotFoundError(f"No view_*.exr files found in {render_dir}")

    print(f"[PIPE] Converting {len(exrs)} EXR files to numpy dataset in {dataset_dir}")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for exr_path in exrs:
        process_exr_to_numpy(exr_path, dataset_dir)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#  DINO lifting per view
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def run_dino_lifting(dataset_dir: Path, features_dir: Path) -> None:
    """Lift DINOv3 features per rendered view."""
    from object_placement.dino_lifting import load_dinov3_backbone, lift_single_view, DEFAULT_IMAGE_SIZE

    #Finding and sorting all RGB view files
    r_gb = sorted(dataset_dir.glob("view_*_rgb.npy"))
    if not r_gb:
        raise FileNotFoundError(f"No view_*_rgb.npy files found in {dataset_dir}")

    print(f"[PIPE] Lifting DINOv3 features for {len(r_gb)} views → {features_dir}")
    features_dir.mkdir(parents=True, exist_ok=True)
    #Load the dino model once
    model = load_dinov3_backbone()

    for rgb_path in r_gb:
        stem = rgb_path.stem.replace("_rgb", "")  # view_000
        #Process the view
        lift_single_view(
            data_dir=dataset_dir,
            view_stem=stem,
            model=model,
            out_dir=features_dir,
            image_size=DEFAULT_IMAGE_SIZE,
        )

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#  Build canonical cloud
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Builds the canonical cloud using the runs model directory. 
def run_build_canonical_cloud(model_dir: Path) -> None:
   
    from object_placement.build_canonical_cloud import build_canonical_cloud
    print("[PIPE] Building canonical cloud…")
    build_canonical_cloud(model_dir, max_points=None)
    
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#  DepthPro on the real scene
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Runs Applie Depth Pro on a single scene image and returns the depth npy path and meta json path
def run_depthpro_depth(scene_image: Path, out_root: Path, device: str = "cuda", fp16: bool = True) -> tuple[Path, Path]:
    
    depth_script = DEPTH_SCRIPTS_DIR / "depthpro_depth.py"
    if not depth_script.exists():
        raise FileNotFoundError(f"Cannot find depthpro_depth.py at {depth_script}")

    if not DEPTHPRO_ROOT.exists():
        raise FileNotFoundError(f"DepthPro repo root not found: {DEPTHPRO_ROOT}")
    if not DEPTHPRO_CKPT.exists():
        raise FileNotFoundError(f"DepthPro checkpoint not found: {DEPTHPRO_CKPT}")

    npy_dir = out_root / "DepthPro"
    png_dir = out_root / "DepthPro_png"
    meta_dir = out_root / "DepthPro_meta"

    out_npy = npy_dir / f"{scene_image.stem}_depth_DEPTHPRO.npy"
    out_png = png_dir / f"{scene_image.stem}_invdepth_DEPTHPRO.png"
    out_json = meta_dir / f"{scene_image.stem}_depthpro_meta.json"

    env = dict(os.environ)
    env["DEPTH_PRO_CHECKPOINT"] = str(DEPTHPRO_CKPT)
    env["PYTHONPATH"] = str(DEPTHPRO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable,
        str(depth_script),
        "--image", str(scene_image),
        "--out-npy", str(out_npy),
        "--out-png", str(out_png),
        "--out-json", str(out_json),
        "--device", device,
    ]
    if fp16:
        cmd.append("--fp16")

    print(f"[DEPTHPRO] Using repo root: {DEPTHPRO_ROOT}")
    print(f"[DEPTHPRO] Using checkpoint: {DEPTHPRO_CKPT}")
    run(cmd, cwd=DEPTHPRO_ROOT, env=env)

    if not out_npy.exists():
        raise FileNotFoundError(f"DepthPro depth npy not found at {out_npy}")
    if not out_json.exists():
        raise FileNotFoundError(f"DepthPro meta json not found at {out_json}")

    return out_npy, out_json


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

#This converts a horizontal field of view (in degrees) and an image width (in pixels) into the cameras focal length in pixels (fx)
def hfov_to_fx(hfov_deg: float, W: int) -> float:
    """fx = (W/2)/tan(hfov/2) with hfov in degrees."""
    hfov = math.radians(hfov_deg)
    return (0.5 * float(W)) / math.tan(0.5 * hfov)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Full-scene localisation (GT metric-depth Sim(3) oracle)
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#This function builds and runs a command that calls the localisation script to localise a 3D model in a scene using a mask, DepthPro depth, Sim(3), and manually supplied camera intrinsics.
def run_full_scene_localise_metric_depth_sim3_manualK(
    model_name: str,
    model_dir: Path,
    scene_image: Path,
    mask_image: Path,
    out_dir: Path,
    metric_depth_npy: Path,
    metric_depth_source: str,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    sim3_thresh_m: float,
    sim3_iters: int,
) -> None:
    """Run localisation using a generic metric-depth map and explicit intrinsics."""
    script = BLENDER_DIR / "full_scene_localise_from_mask_metric_depth.py"
    if not script.exists():
        raise FileNotFoundError(
            f"Cannot find full_scene_localise_from_mask_metric_depth.py at {script}"
        )
    if not metric_depth_npy.exists():
        raise FileNotFoundError(f"Metric depth map not found: {metric_depth_npy}")

    cmd = [
        sys.executable,
        str(script),
        model_name,
        str(scene_image),
        str(mask_image),
        "--out-dir", str(out_dir),
        "--model-dir", str(model_dir),
        "--fx", str(float(fx)),
        "--fy", str(float(fy)),
        "--cx", str(float(cx)),
        "--cy", str(float(cy)),
        "--use-metric-depth-sim3",
        "--metric-depth-path", str(metric_depth_npy),
        "--metric-depth-source", metric_depth_source,
        "--sim3-thresh-m", str(float(sim3_thresh_m)),
        "--sim3-iters", str(int(sim3_iters)),
    ]
    run(cmd)

#This function looks through several trial folders, reads each trial’s sim3_metrics.json, and picks the best one using highest inlier count first and lowest mean error as a tiebreaker.
def choose_best_trial(trial_dirs: list[Path]) -> tuple[Path, dict]:
    """
    Choose best trial based on sim3_metrics.json:
      1) max n_inliers
      2) then min mean_err_m
    """
    #Used to store the best result so far
    best_dir = None
    best_m = None

    #Looping through every directory 
    for d in trial_dirs:
        #Builds the path to the metrics file inside the trial directory
        mp = d / "sim3_metrics.json"
        if not mp.exists():
            print(f"[SELECT] Missing metrics: {mp}")
            continue
        m = read_json(mp)

        #If a best trial hasn't been chosen yet, this one becomes the best one by default
        if best_m is None:
            best_dir, best_m = d, m
            continue
        
        #Reads the inliers from the metrics dictionary, if current one has less inliers then replace with the new one.
        if int(m.get("n_inliers", 0)) > int(best_m.get("n_inliers", 0)):
            best_dir, best_m = d, m
            #This only runs if there is a tie and we need a fallback. lower error is better and is chosen
        elif int(m.get("n_inliers", 0)) == int(best_m.get("n_inliers", 0)):
            if float(m.get("mean_err_m", 1e9)) < float(best_m.get("mean_err_m", 1e9)):
                best_dir, best_m = d, m

    #Checks if anything was found at all and if not raises an error, otherwise returns the directory for the best trial and its metrics.
    if best_dir is None or best_m is None:
        raise RuntimeError("No valid Sim(3) trials produced sim3_metrics.json. Check Sim(3) path / GT metric depth / mask.")
    return best_dir, best_m

#This function copies everything inside one folder into another folder, overwriting any existing files or subfolders with the same names.
def copy_dir_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        out = dst / item.name
        if item.is_dir():
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(item, out)
        else:
            shutil.copy2(item, out)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Main orchestration
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def main() -> None:
    #Setting up the argparser and the arguments we want to be able to run.
    parser = argparse.ArgumentParser(description="End-to-end Blender oracle pipeline using Gen3DSR ground-truth metric depth.")
    parser.add_argument("model_name", help="Model subfolder under: <run_root>/blender/<model_name>")
    parser.add_argument("model_glb", help="Path to GLB model")
    parser.add_argument("scene_image", help="Real scene RGB image (jpg/png)")
    parser.add_argument("scene_mask", help="Binary mask of object in the scene (same res as scene_image)")
    parser.add_argument("--run-root", required=True, help="Main pipeline run root directory")
    parser.add_argument("--blender-exe", type=str, default="blender", help="Path to blender executable")
    parser.add_argument("--num-views", type=int, default=36, help="Number of renders around the object")

    # Ground-truth metric depth oracle
    parser.add_argument(
        "--gt-depth-path",
        type=str,
        required=True,
        help="Path to a pre-generated Gen3DSR GT metric depth .npy aligned to scene_image.",
    )

    # Sim(3) RANSAC settings
    parser.add_argument("--sim3-thresh-m", type=float, default=0.05, help="RANSAC inlier threshold in metres")
    parser.add_argument("--sim3-iters", type=int, default=2000, help="RANSAC iterations")

    # Intrinsics fallback
    parser.add_argument("--hfov-candidates", type=float, nargs="+", default=[45.0, 60.0, 75.0],
                        help="HFOV candidates (deg) when f_px unavailable")

    args = parser.parse_args()

    model_name = args.model_name
    model_glb = Path(args.model_glb).resolve()
    scene_image = Path(args.scene_image).resolve()
    scene_mask = Path(args.scene_mask).resolve()
    blender_exe = Path(args.blender_exe)

    # Where this model's data will live
    run_root = Path(args.run_root).resolve()
    model_dir = run_root / "blender" / model_name
    render_dir = model_dir
    dataset_dir = model_dir / "dataset"
    features_dir = model_dir / "features_dinov3"
    localisation_dir = model_dir / "full_scene_localisation"
    trials_dir = model_dir / "full_scene_localisation_trials"

    print("=== full_blender_pipeline_gt_oracle.py START ===")
    print("[INFO] Model name :", model_name)
    print("[INFO] Model GLB  :", model_glb)
    print("[INFO] Scene image:", scene_image)
    print("[INFO] Scene mask :", scene_mask)
    print("[INFO] Model dir  :", model_dir)

    model_dir.mkdir(parents=True, exist_ok=True)
    
    #Storing the previous hash for the glb. Allows us to detect if there has been a change to the model
    glb_hash_path = model_dir / "source_glb_sha256.txt"
    new_hash = sha256_file(model_glb)
    old_hash = glb_hash_path.read_text(encoding="utf-8").strip() if glb_hash_path.exists() else ""

    #If they are the same force rebuild of the canonical inputs
    if old_hash != new_hash:
        print("[CACHE] GLB changed (or first run). Forcing rebuild of canonical inputs.")
        for d in [model_dir / "canonical", model_dir / "dataset", model_dir / "features_dinov3"]:
            if d.exists():
                shutil.rmtree(d)
        # Clearing renders to make things consistent
        for f in model_dir.glob("view_*.exr"):
            try:
                f.unlink()
            except Exception:
                pass
        for f in model_dir.glob("view_*_cam.npz"):
            try:
                f.unlink()
            except Exception:
                pass
        glb_hash_path.write_text(new_hash, encoding="utf-8")
    else:
        print("[CACHE] GLB unchanged. Reusing cached canonical.")

    # If canonical cloud already exists, skip rendering + lifting
    canonical_feats = model_dir / "canonical" / "canonical_feats.npy"
    canonical_points = model_dir / "canonical" / "canonical_points.npy"

    if canonical_feats.exists() and canonical_points.exists():
        print("[PIPE] Canonical cloud already exists, skipping Blender + lifting stages.")
    else:
        print("[PIPE] Canonical cloud not found; building from scratch.")

        # 1) Blender renders
        run_blender_render(
            blender_exe=blender_exe,
            model_glb=model_glb,
            model_dir=render_dir,
            num_views=args.num_views,
        )
        print("[PIPE] Blender renders completed.")

        # 2) EXR → dataset
        run_exr_to_dataset(render_dir=render_dir, dataset_dir=dataset_dir)
        print("[PIPE] EXR → dataset completed.")

        # 3) DINO lifting
        run_dino_lifting(dataset_dir=dataset_dir, features_dir=features_dir)
        print("[PIPE] DINO lifting completed.")

        # 4) Canonical cloud
        run_build_canonical_cloud(model_dir=model_dir)
        print("[PIPE] Canonical cloud built.")

    # 5) Ground-truth metric depth oracle
    metric_depth_npy = Path(args.gt_depth_path).resolve()
    metric_depth_source = "gt"

    if not metric_depth_npy.exists():
        raise FileNotFoundError(f"GT metric depth map not found: {metric_depth_npy}")

    print(f"[PIPE] Using GT oracle metric depth: {metric_depth_npy}")

    # Read image dimensions directly from the RGB image.
    # We intentionally keep the normal HFOV candidate search so the only changed
    # experimental variable is the depth map.
    from PIL import Image
    with Image.open(scene_image) as im:
        W, H = im.size

    f_px = None
    print(f"[K] Scene dimensions: {W} x {H}")
    #Divide by 2 on each gives the centre point of the image as W anH are the full lenghts, so half way between both is the centre.
    cx = W / 2.0
    cy = H / 2.0

    trials_dir.mkdir(parents=True, exist_ok=True)
    trial_dirs: list[Path] = []

    # Track failures but do not abort if any trial fails
    failed_trials: list[dict] = []

    # If f_px exists, do one run (if it fails, we still raise because there's no fallback)
    if f_px is not None:
        #setting them to the same value assuming square pixels and symettrical focal length
        fx = float(f_px)
        fy = float(f_px)
        out_dir = trials_dir / "exif_fpx"
        #Logging the chosen intrinsics
        print(f"[K] Using f_px={fx:.3f} => fx=fy={fx:.3f}, cx={cx:.1f}, cy={cy:.1f}")
        run_full_scene_localise_metric_depth_sim3_manualK(
            model_name=model_name,
            model_dir=model_dir,
            scene_image=scene_image,
            mask_image=scene_mask,
            out_dir=out_dir,
            metric_depth_npy=metric_depth_npy,
            metric_depth_source=metric_depth_source,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            sim3_thresh_m=args.sim3_thresh_m,
            sim3_iters=args.sim3_iters,
        )
        trial_dirs.append(out_dir)

    else:
        # Multi-HFOV fallback trials: try all, ignore failures, pick best from successes
        print("[K] No f_px in meta; trying HFOV candidates:", args.hfov_candidates)

        #Looping over the input candidates. Right now I try three different ones and it seems to work well.
        for hfov in args.hfov_candidates:
            fx = hfov_to_fx(float(hfov), W)
            fy = fx
            out_dir = trials_dir / f"hfov_{int(round(hfov))}"
            print(f"[K] Trial HFOV={hfov:.1f}° => fx=fy={fx:.3f}, cx={cx:.1f}, cy={cy:.1f}")

            try:
                run_full_scene_localise_metric_depth_sim3_manualK(
                    model_name=model_name,
                    model_dir=model_dir,
                    scene_image=scene_image,
                    mask_image=scene_mask,
                    out_dir=out_dir,
                    metric_depth_npy=metric_depth_npy,
                metric_depth_source=metric_depth_source,
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    sim3_thresh_m=args.sim3_thresh_m,
                    sim3_iters=args.sim3_iters,
                )
                trial_dirs.append(out_dir)
            except Exception as e:
                # Keep going — one HFOV failing should not kill the pipeline.
                err_msg = repr(e)
                print(f"[WARN] HFOV trial failed (hfov={hfov:.1f}°, out_dir={out_dir}). Continuing.\n       err={err_msg}")
                failed_trials.append({
                    "hfov": float(hfov),
                    "out_dir": str(out_dir),
                    "error": err_msg,
                })

        if not trial_dirs:
            # All HFOV trials failed: raise with a useful summary.
            raise RuntimeError(
                "All HFOV trials failed. This usually means intrinsics are too wrong OR the mask/correspondences "
                "don’t support a consistent Sim(3).\n"
                f"Failures:\n{json.dumps(failed_trials, indent=2)}"
            )

    # Choose best trial (requires sim3_metrics.json output from localisation script)
    best_dir, best_metrics = choose_best_trial(trial_dirs)
    print("[SELECT] Best trial:", best_dir)
    print("[SELECT] Best metrics:", json.dumps(best_metrics, indent=2))

    # Copy best trial outputs into the canonical localisation_dir
    copy_dir_contents(best_dir, localisation_dir)

    # Save selection record (also save failures for debugging)
    selection = {
        "best_trial_dir": str(best_dir),
        "best_metrics": best_metrics,
        "metric_depth_source": metric_depth_source,
        "metric_depth_npy": str(metric_depth_npy),
        "hfov_candidates": args.hfov_candidates,
        "used_f_px": None,
        "failed_trials": failed_trials,
        "notes": (
            "Gen3DSR GT-depth oracle experiment. The metric depth source is ground truth, "
            "while the normal HFOV candidate search and Sim(3) selection are preserved "
            "so depth is the primary changed variable."
        ),
    }
    with open(localisation_dir / "best_intrinsics_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)

    print(f"[OUT] Wrote: {localisation_dir/'best_intrinsics_selection.json'}")
    print("[PIPE] Full scene localisation completed.")
    print("=== full_blender_pipeline_gt_oracle.py END ===")


if __name__ == "__main__":
    main()