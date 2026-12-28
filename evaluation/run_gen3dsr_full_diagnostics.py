#!/usr/bin/env python
"""
run_gen3dsr_full_diagnostics.py

Master diagnostic runner for the Image_to_3d / Gen3DSR workflow.

Runs:
1) Optional Blender headless export of all *__placed mesh objects
2) Whole-scene CD/F-score + diagnostic Z-alignment
3) Object-level matching/position/scale evaluation (V4)
4) Automatic sXX -> GT mapping extraction from the object CSV
5) DepthPro-vs-GT same-pixel raycast diagnostic
6) HFOV / intrinsics / Sim3 / pose JSON discovery
7) Combined text log

Place this file in:
    D:/Image_to_3d/evaluation/

Example:
python evaluation/run_gen3dsr_full_diagnostics.py \
  --run-root "D:/Image_to_3d/Runs/..." \
  --scene-id 003126 \
  --blend "D:/Image_to_3d/Runs/.../blender/scene_with_room_guides_leveled_testing.blend" \
  --blender-exe "C:/Program Files/Blender Foundation/Blender 3.5/blender.exe"
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime
from pathlib import Path


def run_command(cmd, title, log_parts, cwd=None):
    print()
    print("=" * 110)
    print(title)
    print("=" * 110)
    print("COMMAND:")
    print(" ".join(f'"{x}"' if " " in str(x) else str(x) for x in cmd))
    print()

    proc = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )

    output = proc.stdout or ""
    print(output, end="" if output.endswith("\n") else "\n")

    log_parts.append(
        "\n".join([
            "=" * 110,
            title,
            "=" * 110,
            "COMMAND:",
            " ".join(str(x) for x in cmd),
            "",
            output,
            f"\nRETURN CODE: {proc.returncode}",
        ])
    )

    if proc.returncode != 0:
        raise RuntimeError(
            f"{title} failed with return code {proc.returncode}."
        )

    return output


def resolve_existing(path, description):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{description} not found: {p}")
    return p


def make_blender_export_helper(helper_path):
    helper = r'''import bpy
import sys
import re
from pathlib import Path


def parse_after_double_dash():
    argv = sys.argv
    if "--" not in argv:
        return []
    return argv[argv.index("--") + 1:]


def arg_value(args, key):
    try:
        i = args.index(key)
    except ValueError:
        raise RuntimeError(f"Missing Blender helper argument: {key}")
    if i + 1 >= len(args):
        raise RuntimeError(f"No value supplied after: {key}")
    return args[i + 1]


def clean_name(name):
    return re.sub(r"\.\d{3}$", "", name)


args = parse_after_double_dash()

run_root = Path(arg_value(args, "--run-root"))
scene_id = arg_value(args, "--scene-id")

objects_dir = run_root / "evaluation_objects"
scene_dir = run_root / "blender" / "placed_scene"

objects_dir.mkdir(parents=True, exist_ok=True)
scene_dir.mkdir(parents=True, exist_ok=True)

placed = []

for obj in bpy.context.scene.objects:
    if obj.type != "MESH":
        continue

    base = clean_name(obj.name)

    if base.endswith("__placed"):
        placed.append(obj)

placed.sort(key=lambda x: clean_name(x.name))

print()
print("=" * 100)
print("BLENDER PLACED-OBJECT EXPORT")
print("=" * 100)
print(f"Found {len(placed)} placed mesh objects.")

if not placed:
    raise RuntimeError(
        "No mesh objects ending in '__placed' were found in the supplied .blend file."
    )

for obj in placed:
    print(f"  {obj.name}")

print()
print("Exporting individual objects...")

for obj in placed:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    filename = clean_name(obj.name) + ".ply"
    out_path = objects_dir / filename

    bpy.ops.export_mesh.ply(
        filepath=str(out_path),
        use_selection=True,
        use_mesh_modifiers=True,
    )

    print(f"  {out_path}")

print()
print("Exporting combined whole scene...")

# Duplicate placed objects so the original scene is not modified.
bpy.ops.object.select_all(action="DESELECT")

for obj in placed:
    obj.select_set(True)

bpy.context.view_layer.objects.active = placed[0]
bpy.ops.object.duplicate()

dupes = list(bpy.context.selected_objects)

if not dupes:
    raise RuntimeError("Failed to duplicate placed objects for combined export.")

bpy.context.view_layer.objects.active = dupes[0]

if len(dupes) > 1:
    bpy.ops.object.join()

joined = bpy.context.view_layer.objects.active

scene_path = scene_dir / f"scene_export_{scene_id}.ply"

bpy.ops.object.select_all(action="DESELECT")
joined.select_set(True)
bpy.context.view_layer.objects.active = joined

bpy.ops.export_mesh.ply(
    filepath=str(scene_path),
    use_selection=True,
    use_mesh_modifiers=True,
)

print(f"  {scene_path}")
print()
print("Blender export complete.")
'''
    helper_path.write_text(helper, encoding="utf-8")


def mapping_from_csv(csv_path):
    mapping = []

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        step_key = None
        gt_key = None

        for original in reader.fieldnames or []:
            low = original.lower()
            if low == "step":
                step_key = original
            if low in {"gt_id", "gt", "gt_index", "matched_gt"}:
                gt_key = original

        if step_key is None or gt_key is None:
            raise RuntimeError(
                f"Could not identify step/GT columns in {csv_path}. "
                f"Columns were: {reader.fieldnames}"
            )

        for row in reader:
            step = str(row.get(step_key, "")).strip()
            gt_id = str(row.get(gt_key, "")).strip()

            if not step or not gt_id:
                continue

            if gt_id.lower() in {"none", "nan", "unmatched", "-1"}:
                continue

            m = re.fullmatch(r"s?(\d+)", step, flags=re.I)
            if not m:
                continue

            mapping.append((int(m.group(1)), int(float(gt_id))))

    mapping.sort()

    if not mapping:
        raise RuntimeError(
            f"No matched sXX -> GT rows could be read from: {csv_path}"
        )

    return ",".join(
        f"s{step:02d}:{gt_id}"
        for step, gt_id in mapping
    )


def hfov_sim3_discovery(run_root):
    keywords = (
        "intrinsic",
        "pose",
        "sim3",
        "local",
        "selection",
        "hfov",
        "focal",
    )

    lines = []
    lines.append("=" * 110)
    lines.append("HFOV / INTRINSICS / SIM3 / POSE DISCOVERY")
    lines.append("=" * 110)

    blender_root = run_root / "blender"

    if not blender_root.exists():
        lines.append(f"No Blender folder found: {blender_root}")
        return "\n".join(lines)

    step_dirs = sorted(
        p for p in blender_root.iterdir()
        if p.is_dir() and re.search(r"_s\d\d$", p.name)
    )

    if not step_dirs:
        lines.append("No *_sXX Blender step directories found.")
        return "\n".join(lines)

    for step_dir in step_dirs:
        lines.append("")
        lines.append("-" * 100)
        lines.append(step_dir.name)
        lines.append("-" * 100)

        candidates = []

        for p in step_dir.rglob("*.json"):
            lname = p.name.lower()

            if any(k in lname for k in keywords):
                candidates.append(p)

        if not candidates:
            lines.append("No likely diagnostic JSON files found.")
            continue

        for p in sorted(candidates):
            lines.append("")
            lines.append(str(p))

            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                formatted = json.dumps(data, indent=2)

                if len(formatted) > 20000:
                    formatted = formatted[:20000] + "\n... [truncated]"

                lines.append(formatted)

            except Exception as e:
                lines.append(f"[Could not parse JSON: {e}]")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )

    parser.add_argument("--run-root", required=True)
    parser.add_argument("--scene-id", required=True)

    parser.add_argument(
        "--blend",
        default=None,
        help="Blend file containing final *__placed objects.",
    )

    parser.add_argument(
        "--blender-exe",
        default="blender",
        help="Full path to blender.exe, or 'blender' if on PATH.",
    )

    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Use already-exported PLYs and skip Blender.",
    )

    parser.add_argument(
        "--gt-root",
        default="E:/3D_FRONT/Gen3DSR/FRONT3D",
    )

    parser.add_argument("--points", type=int, default=1_000_000)

    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    repo_root = script_path.parent.parent
    evaluation_dir = script_path.parent

    run_root = resolve_existing(args.run_root, "Run root")
    gt_root = resolve_existing(args.gt_root, "GT root")

    scene_id = str(args.scene_id).zfill(6)

    annotation = gt_root / "annotation" / f"annotation_{scene_id}.json"
    gt_mesh = gt_root / "sceneobjgt" / f"sceneobjgt_{scene_id}.ply"

    resolve_existing(annotation, "Annotation")
    resolve_existing(gt_mesh, "GT mesh")

    whole_eval = evaluation_dir / "evaluate_gen3dsr_diagnostic.py"
    object_eval = evaluation_dir / "evaluate_gen3dsr_objects_v4.py"
    depth_eval = evaluation_dir / "evaluate_depthpro_vs_gt_pixel_v2.py"

    resolve_existing(whole_eval, "Whole-scene evaluator")
    resolve_existing(object_eval, "Object V4 evaluator")
    resolve_existing(depth_eval, "DepthPro evaluator")

    output_dir = run_root / "diagnostics" / f"scene_{scene_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    objects_dir = run_root / "evaluation_objects"
    scene_pred = (
        run_root
        / "blender"
        / "placed_scene"
        / f"scene_export_{scene_id}.ply"
    )

    object_csv = output_dir / f"object_eval_{scene_id}_v4.csv"
    helper_path = output_dir / "_blender_export_placed_objects.py"
    log_path = output_dir / f"diagnostics_{scene_id}.txt"
    hfov_path = output_dir / f"hfov_sim3_discovery_{scene_id}.txt"

    log_parts = []

    header = textwrap.dedent(
        f"""
        GEN3DSR FULL DIAGNOSTIC RUN
        ==========================
        Timestamp:   {datetime.now().isoformat(timespec="seconds")}
        Scene:       {scene_id}
        Run root:    {run_root}
        Repository:  {repo_root}
        Annotation:  {annotation}
        GT mesh:     {gt_mesh}
        """
    ).strip()

    print(header)
    log_parts.append(header)

    if not args.skip_export:
        if not args.blend:
            raise ValueError(
                "--blend is required unless --skip-export is supplied."
            )

        blend_path = resolve_existing(args.blend, "Blend file")
        make_blender_export_helper(helper_path)

        blender_exe = args.blender_exe

        if (
            Path(blender_exe).suffix.lower() == ".exe"
            or "/" in blender_exe
            or "\\" in blender_exe
        ):
            resolve_existing(blender_exe, "Blender executable")
        elif shutil.which(blender_exe) is None:
            raise FileNotFoundError(
                f"Could not find '{blender_exe}' on PATH. "
                f"Use --blender-exe with the full path to blender.exe."
            )

        run_command(
            [
                blender_exe,
                "--background",
                str(blend_path),
                "--python",
                str(helper_path),
                "--",
                "--run-root",
                str(run_root),
                "--scene-id",
                scene_id,
            ],
            "1. BLENDER EXPORT",
            log_parts,
            cwd=repo_root,
        )
    else:
        msg = (
            "1. BLENDER EXPORT\n"
            "Skipped by --skip-export; using existing exports."
        )
        print("\n" + msg)
        log_parts.append(msg)

    resolve_existing(scene_pred, "Whole-scene prediction export")
    resolve_existing(objects_dir, "Individual object export directory")

    object_plys = sorted(objects_dir.glob("*.ply"))
    if not object_plys:
        raise FileNotFoundError(
            f"No PLY files found in {objects_dir}"
        )

    run_command(
        [
            sys.executable,
            str(whole_eval),
            "--pred",
            str(scene_pred),
            "--gt",
            str(gt_mesh),
            "--annotation",
            str(annotation),
            "--points",
            str(args.points),
        ],
        "2. WHOLE-SCENE CD / F-SCORE + Z-ALIGNMENT DIAGNOSTIC",
        log_parts,
        cwd=repo_root,
    )

    run_command(
        [
            sys.executable,
            str(object_eval),
            "--run-root",
            str(run_root),
            "--pred-dir",
            str(objects_dir),
            "--annotation",
            str(annotation),
            "--csv",
            str(object_csv),
        ],
        "3. OBJECT MATCHING / XYZ / SCALE DIAGNOSTIC",
        log_parts,
        cwd=repo_root,
    )

    resolve_existing(object_csv, "Object evaluator CSV")

    mapping = mapping_from_csv(object_csv)

    mapping_text = (
        "=" * 110
        + "\n4. AUTOMATIC STEP -> GT MAPPING\n"
        + "=" * 110
        + f"\n{mapping}\n"
    )
    print("\n" + mapping_text)
    log_parts.append(mapping_text)

    # Stage 5 only applies when this run actually contains DepthPro output.
    # GT-depth oracle runs deliberately do not contain DepthPro maps.
    depthpro_files = list(run_root.rglob("*_depth_DEPTHPRO.npy"))

    if depthpro_files:
        run_command(
            [
                sys.executable,
                str(depth_eval),
                "--run-root",
                str(run_root),
                "--gt",
                str(gt_mesh),
                "--map",
                mapping,
            ],
            "5. DEPTHPRO VS GT SAME-PIXEL RAYCAST DIAGNOSTIC",
            log_parts,
            cwd=repo_root,
        )
    else:
        skip_text = (
            "=" * 110
            + "\n5. DEPTHPRO VS GT SAME-PIXEL RAYCAST DIAGNOSTIC\n"
            + "=" * 110
            + "\n[SKIPPED] No DepthPro map exists under this run root.\n"
            + "This is expected for GT-depth oracle runs; Stage 5 is not applicable.\n"
        )

        print("\n" + skip_text)
        log_parts.append(skip_text)

    hfov_report = hfov_sim3_discovery(run_root)
    hfov_path.write_text(hfov_report, encoding="utf-8")

    print()
    print(hfov_report)

    log_parts.append(
        "\n".join([
            "=" * 110,
            "6. HFOV / SIM3 DISCOVERY",
            "=" * 110,
            f"Report saved to: {hfov_path}",
            "",
            hfov_report,
        ])
    )

    final_summary = textwrap.dedent(
        f"""
        ==============================================================================================================
        DIAGNOSTIC RUN COMPLETE
        ==============================================================================================================
        Scene:             {scene_id}
        Whole scene PLY:   {scene_pred}
        Object PLY folder: {objects_dir}
        Object CSV:        {object_csv}
        HFOV/Sim3 report:  {hfov_path}
        Full log:          {log_path}

        Recovered mapping:
          {mapping}

        Diagnostic logic:
          Raw CD/F-score
              -> final benchmark error

          Z-aligned CD/F-score
              -> how much is explained by global metric-depth placement

          Object-level XYZ/scale
              -> separates localisation and object-size failure

          DepthPro-vs-GT
              -> tests whether upstream depth bias predicts final Z bias

          HFOV/Sim3 discovery
              -> provides the next evidence for intrinsics/scale diagnosis
        """
    ).strip()

    print("\n" + final_summary)
    log_parts.append(final_summary)

    log_path.write_text(
        "\n\n".join(log_parts),
        encoding="utf-8",
    )

    print(f"\nSaved combined log: {log_path}")


if __name__ == "__main__":
    main()