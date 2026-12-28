#!/usr/bin/env python3
"""
main_user_room_gt_depth_gtK_oracle.py

Focused Gen3DSR GT-depth + GT-intrinsics oracle experiment.

This script intentionally DOES NOT rerun object removal, segmentation, inpainting,
or Meshy. Instead it reuses the masks and GLBs from an existing normal/baseline
run, replaces only the metric depth used by the localisation stage with
Gen3DSR ground-truth depth and ground-truth camera intrinsics, and writes all oracle outputs to a separate run root.

That makes the comparison much cleaner:
    same RGB
    same masks
    same Meshy GLBs
    same DINO/Sim(3) localisation machinery
    different metric depth source only: DepthPro -> Gen3DSR GT depth
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

# Reuse stable helpers from the normal main pipeline without modifying it.
from main import (
    setup_logging,
    repo_root,
    img_uuid_from_bytes,
    get_meshy_glbs,
    _infer_step_stem_from_glb,
    stage_place_objects,
    stage_postprocess_objects,
)

from tools.config_loader import load_config


def run(cmd: list[str]) -> None:
    logging.info("[RUN] %s", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True)


def copy_final_masks(baseline_run_root: Path, oracle_run_root: Path) -> None:
    src = baseline_run_root / "final_masks"
    dst = oracle_run_root / "final_masks"

    if not src.exists():
        raise FileNotFoundError(f"Baseline final_masks directory not found: {src}")

    if dst.exists():
        shutil.rmtree(dst)

    shutil.copytree(src, dst)
    logging.info("[ORACLE] Copied final masks: %s -> %s", src, dst)


def reuse_canonical_cache(
    baseline_run_root: Path,
    oracle_run_root: Path,
    model_name: str,
) -> None:
    """
    Reuse only the canonical localisation cache from the baseline run.

    We deliberately do NOT copy normal full_scene_localisation outputs, so there
    is no possibility of accidentally evaluating the baseline DepthPro pose.
    """
    src_model = baseline_run_root / "blender" / model_name
    dst_model = oracle_run_root / "blender" / model_name
    dst_model.mkdir(parents=True, exist_ok=True)

    src_canonical = src_model / "canonical"
    dst_canonical = dst_model / "canonical"

    if src_canonical.exists():
        if dst_canonical.exists():
            shutil.rmtree(dst_canonical)
        shutil.copytree(src_canonical, dst_canonical)
        logging.info("[CACHE] Reused canonical cache for %s", model_name)
    else:
        logging.info(
            "[CACHE] No baseline canonical cache for %s; oracle Blender pipeline will rebuild it.",
            model_name,
        )

    # The Blender pipeline uses this hash to decide whether the canonical cache
    # belongs to the current GLB. Copy it alongside the canonical cloud.
    src_hash = src_model / "source_glb_sha256.txt"
    dst_hash = dst_model / "source_glb_sha256.txt"
    if src_hash.exists():
        shutil.copy2(src_hash, dst_hash)


def generate_gt_depth(
    *,
    scene_id: str,
    gt_root: Path,
    scene_image: Path,
    oracle_run_root: Path,
) -> Path:
    generator = (
        repo_root()
        / "object_placement"
        / "blender"
        / "generate_gen3dsr_gt_depth.py"
    ).resolve()

    if not generator.exists():
        raise FileNotFoundError(
            f"GT depth generator not found: {generator}\n"
            "Place generate_gen3dsr_gt_depth.py under object_placement/blender/."
        )

    out_dir = oracle_run_root / "gt_depth"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / f"rgb_{scene_id}_depth_GT.npy"

    cmd = [
        sys.executable,
        str(generator),
        "--scene-id", scene_id,
        "--gt-root", str(gt_root),
        "--image", str(scene_image),
        "--output", str(out_npy),
    ]

    run(cmd)

    if not out_npy.exists():
        raise FileNotFoundError(f"GT depth generator did not create: {out_npy}")

    logging.info("[ORACLE] GT depth ready: %s", out_npy)
    return out_npy


def run_oracle_blender_for_glb(
    *,
    oracle_pipeline_script: Path,
    blender_exe: Path,
    model_name: str,
    glb_path: Path,
    scene_image: Path,
    scene_mask: Path,
    oracle_run_root: Path,
    gt_depth_npy: Path,
    num_views: int,
    sim3_thresh_m: float,
    sim3_iters: int,
) -> None:
    for p, label in [
        (oracle_pipeline_script, "oracle Blender pipeline"),
        (glb_path, "GLB"),
        (scene_image, "scene image"),
        (scene_mask, "scene mask"),
        (gt_depth_npy, "GT depth"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")

    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}")

    cmd = [
        sys.executable,
        str(oracle_pipeline_script),
        model_name,
        str(glb_path),
        str(scene_image),
        str(scene_mask),
        "--run-root", str(oracle_run_root),
        "--blender-exe", str(blender_exe),
        "--num-views", str(int(num_views)),
        "--gt-depth-path", str(gt_depth_npy),
        "--sim3-thresh-m", str(float(sim3_thresh_m)),
        "--sim3-iters", str(int(sim3_iters)),
    ]

    run(cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run a GT-depth + GT-intrinsics oracle localisation experiment using masks and Meshy "
            "GLBs from an existing normal pipeline run."
        )
    )

    p.add_argument(
        "--image",
        required=True,
        help="Original Gen3DSR RGB image used by the baseline run.",
    )
    p.add_argument(
        "--scene-id",
        required=True,
        help="Gen3DSR scene ID, e.g. 004191.",
    )
    p.add_argument(
        "--baseline-run-root",
        required=True,
        help="Existing normal/DepthPro run to reuse masks and Meshy GLBs from.",
    )
    p.add_argument(
        "--gt-root",
        default=r"E:/3D_FRONT/Gen3DSR/FRONT3D",
        help="Gen3DSR FRONT3D root containing sceneobjgt/ and annotation/.",
    )
    p.add_argument(
        "--oracle-run-root",
        default="",
        help=(
            "Optional explicit oracle output directory. By default a sibling of "
            "the baseline run named <baseline>__GT_DEPTH_GTK_ORACLE is used."
        ),
    )
    p.add_argument(
        "--num-views",
        type=int,
        default=36,
        help="Canonical Blender render count if a cache must be rebuilt.",
    )
    p.add_argument(
        "--sim3-thresh-m",
        type=float,
        default=0.15,
        help="Sim(3) RANSAC inlier threshold; default matches normal main pipeline.",
    )
    p.add_argument(
        "--sim3-iters",
        type=int,
        default=5000,
        help="Sim(3) RANSAC iterations; default matches normal main pipeline.",
    )
    p.add_argument(
        "--skip-postprocess",
        action="store_true",
        help="Skip the normal upright/flatten postprocess after placement.",
    )

    return p


def main() -> int:
    setup_logging()
    args = build_parser().parse_args()

    root = repo_root()
    cfg = load_config(root)

    scene_id = str(args.scene_id).strip()
    image_path = Path(args.image).expanduser().resolve()
    baseline_run_root = Path(args.baseline_run_root).expanduser().resolve()
    gt_root = Path(args.gt_root).expanduser().resolve()

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not baseline_run_root.exists():
        raise FileNotFoundError(f"Baseline run root not found: {baseline_run_root}")
    if not gt_root.exists():
        raise FileNotFoundError(f"Gen3DSR GT root not found: {gt_root}")

    if args.oracle_run_root:
        oracle_run_root = Path(args.oracle_run_root).expanduser().resolve()
    else:
        oracle_run_root = baseline_run_root.parent / (
            baseline_run_root.name + "__GT_DEPTH_GTK_ORACLE"
        )

    oracle_run_root.mkdir(parents=True, exist_ok=True)

    logging.info("=== main_user_room_gt_depth_gtK_oracle.py START ===")
    logging.info("[ORACLE] Scene ID          : %s", scene_id)
    logging.info("[ORACLE] Image             : %s", image_path)
    logging.info("[ORACLE] Baseline run      : %s", baseline_run_root)
    logging.info("[ORACLE] Oracle run        : %s", oracle_run_root)
    logging.info("[ORACLE] GT root           : %s", gt_root)

    # Save experiment provenance immediately.
    experiment_meta = {
        "experiment": "Gen3DSR GT metric-depth + GT-intrinsics oracle",
        "scene_id": scene_id,
        "image": str(image_path),
        "baseline_run_root": str(baseline_run_root),
        "oracle_run_root": str(oracle_run_root),
        "gt_root": str(gt_root),
        "design": {
            "reuse_baseline_masks": True,
            "reuse_baseline_meshy_glbs": True,
            "reuse_baseline_canonical_cache_when_available": True,
            "rerun_object_removal": False,
            "rerun_meshy": False,
            "metric_depth_source": "Gen3DSR ground truth",
            "camera_strategy": "Gen3DSR ground-truth K; no HFOV search",
            "sim3_thresh_m": float(args.sim3_thresh_m),
            "sim3_iters": int(args.sim3_iters),
        },
    }
    (oracle_run_root / "oracle_experiment.json").write_text(
        json.dumps(experiment_meta, indent=2),
        encoding="utf-8",
    )

    # Reuse the exact masks produced by the normal run.
    copy_final_masks(baseline_run_root, oracle_run_root)

    # Reuse the exact Meshy GLBs from the normal run.
    glbs = get_meshy_glbs(baseline_run_root)
    if not glbs:
        raise RuntimeError(
            f"No Meshy GLBs found in baseline run: {baseline_run_root / 'meshy'}"
        )
    logging.info("[ORACLE] Reusing %d baseline GLB(s).", len(glbs))

    # Generate one pixel-aligned GT metric-depth map for this scene.
    gt_depth_npy = generate_gt_depth(
        scene_id=scene_id,
        gt_root=gt_root,
        scene_image=image_path,
        oracle_run_root=oracle_run_root,
    )

    oracle_pipeline_script = (
        root / "object_placement" / "full_blender_pipeline_gt_depth_gtK_oracle.py"
    ).resolve()

    if not oracle_pipeline_script.exists():
        raise FileNotFoundError(
            f"Oracle Blender pipeline not found: {oracle_pipeline_script}\n"
            "Place full_blender_pipeline_gt_depth_gtK_oracle.py under object_placement/."
        )

    blender_exe_str = str(cfg.get("blender", {}).get("exe", "")).strip()
    if not blender_exe_str:
        raise RuntimeError("Missing cfg['blender']['exe']")
    blender_exe = Path(blender_exe_str).expanduser()
    if not blender_exe.is_absolute():
        blender_exe = (root / blender_exe).resolve()

    img_id = img_uuid_from_bytes(image_path)
    oracle_final_masks = oracle_run_root / "final_masks"

    successful = 0
    failures: list[dict] = []

    for glb in glbs:
        step_stem = _infer_step_stem_from_glb(glb)
        if not step_stem:
            logging.warning("[ORACLE] Cannot infer step stem from GLB: %s", glb)
            continue

        scene_mask = oracle_final_masks / f"{step_stem}_mask.png"
        if not scene_mask.exists():
            logging.warning(
                "[ORACLE] Missing corresponding mask for %s: %s",
                glb.name,
                scene_mask,
            )
            continue

        model_name = f"{img_id}_{step_stem}"

        # Reuse only canonical data; never copy baseline localisation results.
        reuse_canonical_cache(
            baseline_run_root=baseline_run_root,
            oracle_run_root=oracle_run_root,
            model_name=model_name,
        )

        try:
            run_oracle_blender_for_glb(
                oracle_pipeline_script=oracle_pipeline_script,
                blender_exe=blender_exe,
                model_name=model_name,
                glb_path=glb,
                scene_image=image_path,
                scene_mask=scene_mask,
                oracle_run_root=oracle_run_root,
                gt_depth_npy=gt_depth_npy,
                num_views=args.num_views,
                sim3_thresh_m=args.sim3_thresh_m,
                sim3_iters=args.sim3_iters,
            )
            successful += 1
            logging.info("[ORACLE] Localised %s", glb.name)
        except Exception as exc:
            logging.exception("[ORACLE] Localisation failed for %s", glb)
            failures.append(
                {
                    "glb": str(glb),
                    "model_name": model_name,
                    "error": repr(exc),
                }
            )

    if successful == 0:
        raise RuntimeError(
            "No oracle object localisations succeeded. "
            f"Failures: {json.dumps(failures, indent=2)}"
        )

    # Place the SAME baseline GLBs using the newly generated oracle pose packets.
    placed_blend: Optional[Path] = stage_place_objects(
        run_root=oracle_run_root,
        image_path=image_path,
        img_id=img_id,
        glbs=glbs,
        cfg=cfg,
    )

    if (
        placed_blend is not None
        and placed_blend.exists()
        and not args.skip_postprocess
    ):
        stage_postprocess_objects(
            placed_blend=placed_blend,
            cfg=cfg,
        )

    experiment_meta.update(
        {
            "gt_depth_npy": str(gt_depth_npy),
            "n_baseline_glbs": len(glbs),
            "n_successful_oracle_localisations": successful,
            "failures": failures,
            "placed_scene_blend": (
                str(placed_blend)
                if placed_blend is not None and placed_blend.exists()
                else None
            ),
            "status": "complete",
        }
    )
    (oracle_run_root / "oracle_experiment.json").write_text(
        json.dumps(experiment_meta, indent=2),
        encoding="utf-8",
    )

    logging.info("[ORACLE] Successful localisations: %d/%d", successful, len(glbs))
    logging.info("[ORACLE] GT depth: %s", gt_depth_npy)
    logging.info("[ORACLE] Placed scene: %s", placed_blend)
    logging.info("[ORACLE] Outputs: %s", oracle_run_root)
    logging.info("=== main_user_room_gt_depth_gtK_oracle.py END ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())