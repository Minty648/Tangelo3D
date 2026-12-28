#!/usr/bin/env python3
"""
Standalone room alignment and object settling pipeline.

Stages:
1. Import room GLB into existing placed-object Blender scene.
2. Generate depth-based floor and back-wall guides.
3. Open Blender for manual room alignment.
4. Align object rotations to the floor guide.
5. Drop objects onto room geometry.

Uses existing:
    create_depth_guides.py
    align_objects_to_floor_guide.py
    drop_objects.py

Does not rerun depth estimation, object reconstruction,
pose estimation or camera calibration.
"""

from __future__ import annotations

import argparse
import subprocess
import shutil
import sys
from pathlib import Path


BOOTSTRAP = r'''
import bpy
import sys
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]

source, room_glb, output = map(Path, args[:3])
room_collection_name = args[3]

bpy.ops.wm.open_mainfile(filepath=str(source))

# Keep a consistent collection layout, even when no roof meshes exist.
roof_collection = bpy.data.collections.get("Roof")
if roof_collection is None:
    roof_collection = bpy.data.collections.new("Roof")
    bpy.context.scene.collection.children.link(roof_collection)
    print("ROOF_COLLECTION_CREATED")
else:
    print("ROOF_COLLECTION_EXISTS")

if bpy.data.collections.get(room_collection_name):
    raise RuntimeError(
        f"Collection {room_collection_name!r} already exists. "
        "Use a room-free input scene."
    )

existing = set(bpy.data.objects)

bpy.ops.import_scene.gltf(filepath=str(room_glb))

imported = set(bpy.data.objects) - existing

if not imported:
    raise RuntimeError("No objects imported from room GLB")

room_collection = bpy.data.collections.new(
    room_collection_name
)

bpy.context.scene.collection.children.link(
    room_collection
)

for obj in imported:
    for coll in list(obj.users_collection):
        coll.objects.unlink(obj)

    room_collection.objects.link(obj)

root_objects = [
    obj for obj in imported
    if obj.parent not in imported
]

controller = bpy.data.objects.new(
    "Room_Alignment_Control",
    None
)

room_collection.objects.link(controller)

controller.empty_display_type = 'CUBE'
controller.empty_display_size = 1.0

for obj in root_objects:
    world = obj.matrix_world.copy()
    obj.parent = controller
    obj.matrix_world = world

bpy.ops.object.select_all(action='DESELECT')

controller.select_set(True)
bpy.context.view_layer.objects.active = controller

bpy.ops.wm.save_as_mainfile(filepath=str(output))

print("ROOM_SETUP_SAVED", output)
'''


def main() -> int:

    ap = argparse.ArgumentParser(
        description=__doc__
    )

    ap.add_argument(
        '--blender',
        type=Path,
        required=True
    )

    ap.add_argument(
        '--scene',
        type=Path,
        required=True,
        help='Existing placed-object .blend without room'
    )

    ap.add_argument(
        '--room',
        type=Path,
        required=True,
        help='Room GLB'
    )

    ap.add_argument(
        '--depth-npy',
        type=Path,
        required=True,
        help='Depth map matching the experimental scene'
    )

    ap.add_argument(
        '--guides-script',
        type=Path,
        help='Path to create_depth_guides.py'
    )

    ap.add_argument(
        '--align-script',
        type=Path,
        help='Path to align_objects_to_floor_guide.py'
    )

    ap.add_argument(
        '--drop-script',
        type=Path,
        required=True,
        help='Path to drop_objects.py'
    )

    ap.add_argument(
        '--out-dir',
        type=Path,
        required=True
    )

    ap.add_argument(
        '--room-collection',
        default='Room'
    )

    ap.add_argument(
        '--targets',
        default='PlacedObjects'
    )

    ap.add_argument(
        '--guides-collection',
        default='Guides'
    )

    ap.add_argument(
        '--floor-guide',
        default='Guide_Floor'
    )

    ap.add_argument(
        '--object-down-axis',
        default='0,0,-1'
    )

    ap.add_argument(
        '--backwall-percentile',
        type=float,
        default=98.0
    )

    ap.add_argument(
        '--backwall-margin',
        type=float,
        default=0.02
    )

    ap.add_argument(
        '--backwall-axis',
        default='-Z'
    )

    ap.add_argument(
        '--wall-size',
        type=float,
        default=20.0
    )

    ap.add_argument(
        '--floor-size',
        type=float,
        default=20.0
    )

    ap.add_argument(
        '--hide-guides',
        action='store_true'
    )

    ap.add_argument(
        '--passes',
        type=int,
        default=12
    )

    ap.add_argument(
        '--margin',
        type=float,
        default=0.0005
    )

    ap.add_argument(
        '--no-promote-to-anchors',
        action='store_true'
    )

    ap.add_argument(
        '--debug',
        action='store_true'
    )

    args = ap.parse_args()

    # ---------------------------------------------
    # Resolve script locations
    # ---------------------------------------------

    if args.guides_script is None:
        args.guides_script = (
            args.drop_script.parent /
            'create_depth_guides.py'
        )

    if args.align_script is None:
        args.align_script = (
            args.drop_script.parent /
            'align_objects_to_floor_guide.py'
        )

    # ---------------------------------------------
    # Validate input files
    # ---------------------------------------------

    for name in (
        'blender',
        'scene',
        'room',
        'depth_npy',
        'guides_script',
        'align_script',
        'drop_script'
    ):

        p = getattr(args, name).expanduser().resolve()

        if not p.is_file():
            ap.error(
                f'--{name.replace("_", "-")} '
                f'not found: {p}'
            )

        setattr(args, name, p)

    # ---------------------------------------------
    # Output locations
    # ---------------------------------------------

    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    room_setup = (
        out / 'scene_with_room_unaligned.blend'
    )

    working = (
        out / 'scene_with_room_guides_manual.blend'
    )

    leveled = (
        out / 'scene_with_room_guides_leveled.blend'
    )

    final = (
        out / 'scene_with_room_and_dropped.blend'
    )

    bootstrap = (
        out / '_setup_room_in_blender.py'
    )

    # Protect existing results

    if any(
        p.exists()
        for p in (
            room_setup,
            working,
            out / 'scene_placed_objects_leveled.blend',
            leveled,
            final
        )
    ):
        ap.error(
            f'Output already exists in {out}. '
            'Choose a fresh --out-dir to protect '
            'existing results.'
        )

    bootstrap.write_text(
        BOOTSTRAP,
        encoding='utf-8'
    )

    # =============================================
    # STAGE 1: IMPORT ROOM
    # =============================================

    print(
        '\n[1/5] Importing room GLB...',
        flush=True
    )

    subprocess.run(
        [
            str(args.blender),
            '-b',
            '--python',
            str(bootstrap),
            '--',
            str(args.scene),
            str(args.room),
            str(room_setup),
            args.room_collection
        ],
        check=True
    )

    if not room_setup.is_file():
        raise RuntimeError(
            'Room import did not produce output'
        )

    # =============================================
    # STAGE 2: GENERATE DEPTH GUIDES
    # =============================================

    print(
        '\n[2/5] Creating floor and wall guides...',
        flush=True
    )

    cmd = [
        str(args.blender),
        '-b',
        str(room_setup),
        '--python',
        str(args.guides_script),
        '--',

        '--in-blend',
        str(room_setup),

        '--out-blend',
        str(working),

        '--depth-npy',
        str(args.depth_npy),

        '--targets',
        args.targets,

        '--guides-collection',
        args.guides_collection,

        '--backwall-percentile',
        str(args.backwall_percentile),

        '--backwall-margin',
        str(args.backwall_margin),

        f'--backwall-axis={args.backwall_axis}',

        '--wall-size',
        str(args.wall_size),

        '--floor-size',
        str(args.floor_size),

        '--replace-existing'
    ]

    if args.hide_guides:
        cmd.append('--hide-guides')

    if args.debug:
        cmd.append('--debug')

    subprocess.run(
        cmd,
        check=True
    )

    if not working.is_file():
        raise RuntimeError(
            'Guide generation failed'
        )

    # =============================================
    # STAGE 3: MANUAL ROOM ALIGNMENT
    # =============================================

    baseline_mtime = (
        working.stat().st_mtime_ns
    )

    print(
        '\n[3/5] Opening Blender for manual room alignment.'
    )

    print(
        'Move, rotate and scale Room_Alignment_Control.'
    )

    print(
        'Keep the camera and placed objects unchanged.'
    )

    print(
        'Save with Ctrl+S and close Blender.',
        flush=True
    )

    subprocess.run(
        [
            str(args.blender),
            str(working)
        ],
        check=False
    )

    if (
        not working.exists()
        or working.stat().st_mtime_ns == baseline_mtime
    ):

        print(
            '\nNo saved changes detected.'
        )

        print(
            'Skipping alignment and drop.'
        )

        return 1


    # =============================================
    # STAGE 4: ALIGN OBJECTS TO FLOOR GUIDE
    # =============================================

    print(
        '\n[4/5] Aligning PlacedObjects and Roof to floor guide...',
        flush=True
    )

    # First align PlacedObjects
    intermediate = out / 'scene_placed_objects_leveled.blend'

    cmd = [
        str(args.blender),
        '-b',
        '--python', str(args.align_script),
        '--',
        '--in-blend', str(working),
        '--out-blend', str(intermediate),
        '--floor-guide', args.floor_guide,
        '--targets', args.targets,
        '--object-down-axis', args.object_down_axis
    ]

    if args.debug:
        cmd.append('--debug')

    subprocess.run(cmd, check=True)

    # Check for roof meshes before invoking the aligner (which rejects empty targets).
    roof_probe = out / '_check_roof_meshes.py'
    roof_probe.write_text(
        'import bpy\n'
        'coll = bpy.data.collections.get("Roof")\n'
        'has_meshes = bool(coll and any(obj.type == "MESH" for obj in coll.all_objects))\n'
        'print("ROOF_HAS_MESHES=" + ("1" if has_meshes else "0"))\n',
        encoding='utf-8'
    )
    probe = subprocess.run(
        [str(args.blender), '-b', str(intermediate), '--python', str(roof_probe)],
        check=True, capture_output=True, text=True
    )
    print(probe.stdout, end='', flush=True)
    if 'ROOF_HAS_MESHES=1' not in probe.stdout and 'ROOF_HAS_MESHES=0' not in probe.stdout:
        raise RuntimeError('Could not determine whether Roof contains meshes')

    if 'ROOF_HAS_MESHES=0' in probe.stdout:
        print('[ROT] Roof has no mesh objects; skipping Roof alignment.', flush=True)
        shutil.copy2(intermediate, leveled)
    else:
        # Then align Roof objects
        cmd = [
            str(args.blender),
            '-b',
            '--python', str(args.align_script),
            '--',
            '--in-blend', str(intermediate),
            '--out-blend', str(leveled),
            '--floor-guide', args.floor_guide,
            '--targets', 'Roof',
            '--object-down-axis', args.object_down_axis
        ]
        if args.debug:
            cmd.append('--debug')
        subprocess.run(cmd, check=True)

    if not leveled.is_file():
        raise RuntimeError(
            'Floor alignment did not create output'
        )


    # =============================================
    # STAGE 5: DROP OBJECTS ONTO ROOM
    # =============================================

    print(
        '\n[5/5] Settling objects onto room...',
        flush=True
    )

    cmd = [
        str(args.blender),
        '-b',

        '--python',
        str(args.drop_script),

        '--',

        '--in-blend',
        str(leveled),

        '--out-blend',
        str(final),

        '--anchors',
        args.room_collection,

        '--targets',
        args.targets,

        '--passes',
        str(args.passes),

        '--margin',
        str(args.margin)
    ]

    if not args.no_promote_to_anchors:
        cmd.append('--promote-to-anchors')

    if args.debug:
        cmd.append('--debug')

    subprocess.run(
        cmd,
        check=True
    )

    if not final.is_file():
        raise RuntimeError(
            'Drop stage did not create final blend'
        )

    # =============================================
    # FINISHED
    # =============================================

    print('\n' + '=' * 60)

    print('ROOM PIPELINE COMPLETE')

    print('=' * 60)

    print(
        '\nManually aligned room:',
        working
    )

    print(
        '\nFloor-levelled scene:',
        leveled
    )

    print(
        '\nFinal settled scene:',
        final
    )

    return 0


if __name__ == '__main__':
    sys.exit(main())
