# blender_render.py

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Matrix

def get_camera_K_and_extrinsics(cam, scene):
    """
    Returns OpenCV-style intrinsics K and extrinsics (R, t):

      - Coordinate system: +X right, +Y down, +Z forward.
      - K is consistent with Blender's angle_x / angle_y and resolution.
    """
    camd = cam.data
    render = scene.render

    # --- Intrinsics from FOV ------------------------------------------------
    # Effective resolution in pixels
    w = render.resolution_x * render.resolution_percentage / 100.0
    h = render.resolution_y * render.resolution_percentage / 100.0

    # Blender stores horizontal and vertical FOV here (already accounts for sensor_fit etc.)
    angle_x = camd.angle_x
    angle_y = camd.angle_y

    fx = w / (2.0 * np.tan(angle_x / 2.0))
    fy = h / (2.0 * np.tan(angle_y / 2.0))
    cx = w / 2.0
    cy = h / 2.0

    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # --- Extrinsics: world -> Blender camera --------------------------------
    # cam.matrix_world: camera -> world
    Mw = cam.matrix_world
    M_world2cam_blender = Mw.inverted()  # 4x4 matrix

    # --- Convert Blender-camera coords to OpenCV camera coords --------------
    # Blender/OpenGL: +X right, +Y up, -Z forward
    # OpenCV:         +X right, +Y down, +Z forward
    # So apply S = diag(1, -1, -1) in camera space.
    S = Matrix((
        (1.0,  0.0,  0.0, 0.0),
        (0.0, -1.0,  0.0, 0.0),
        (0.0,  0.0, -1.0, 0.0),
        (0.0,  0.0,  0.0, 1.0),
    ))

    M_world2cam_cv = S @ M_world2cam_blender

    # Extract R, t (3x3, 3x1)
    R = np.array([[M_world2cam_cv[0][0], M_world2cam_cv[0][1], M_world2cam_cv[0][2]],
                  [M_world2cam_cv[1][0], M_world2cam_cv[1][1], M_world2cam_cv[1][2]],
                  [M_world2cam_cv[2][0], M_world2cam_cv[2][1], M_world2cam_cv[2][2]]],
                 dtype=np.float64)

    t = np.array([[M_world2cam_cv[0][3]],
                  [M_world2cam_cv[1][3]],
                  [M_world2cam_cv[2][3]]],
                 dtype=np.float64)

    return K, R, t


def parse_args():
    """
    Expect:
      blender -b -P blender_render.py -- model.glb output_dir num_views
    """
    argv = sys.argv
    if "--" not in argv:
        print("No CLI args found. Usage: -P blender_render.py -- model.glb output_dir [num_views]")
        sys.exit(1)

    cli = argv[argv.index("--") + 1:]
    if len(cli) < 2:
        print("Usage inside Blender: -P blender_render.py -- model.glb output_dir [num_views]")
        sys.exit(1)

    model_path = cli[0]
    output_dir = cli[1]
    num_views = int(cli[2]) if len(cli) > 2 else 36

    return model_path, output_dir, num_views


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)


def import_model(filepath):
    filepath = bpy.path.abspath(filepath)
    if filepath.lower().endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=filepath)
    else:
        raise ValueError(f"Unsupported model format: {filepath}")

    imported = [obj for obj in bpy.context.selected_objects]
    if not imported:
        raise RuntimeError("No objects imported. Check MODEL_PATH.")

    main_obj = imported[0]
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    main_obj.location = (0.0, 0.0, 0.0)
    return main_obj


def create_camera_and_empty(radius=3.0, elevation_deg=20.0):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'

    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0.0, 0.0, 0.0))
    pivot = bpy.context.active_object
    pivot.name = "CameraPivot"

    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "RenderCamera"
    cam.parent = pivot

    elev_rad = math.radians(elevation_deg)
    x = 0.0
    y = -radius * math.cos(elev_rad)
    z = radius * math.sin(elev_rad)
    cam.location = (x, y, z)

    track = cam.constraints.new(type='TRACK_TO')
    track.target = pivot
    track.track_axis = 'TRACK_NEGATIVE_Z'
    track.up_axis = 'UP_Y'

    scene.camera = cam
    return cam, pivot


def setup_render_settings(output_dir):
    scene = bpy.context.scene
    ensure_dir(output_dir)

    scene.render.engine = 'CYCLES'
    scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    scene.render.image_settings.color_depth = '32'
    scene.render.image_settings.exr_codec = 'ZIP'

    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100

    view_layer = bpy.context.view_layer
    view_layer.use_pass_z = True
    view_layer.use_pass_position = True

    scene.use_nodes = True
    tree = scene.node_tree
    if "Render Layers" not in tree.nodes:
        tree.nodes.new(type="CompositorNodeRLayers")


def render_views(pivot, num_views, output_dir):
    scene = bpy.context.scene
    cam = scene.camera  # our RenderCamera

    for i in range(num_views):
        angle = 2.0 * math.pi * (i / num_views)
        pivot.rotation_euler[2] = angle

        filename = f"view_{i:03d}.exr"
        scene.render.filepath = os.path.join(output_dir, filename)

        print(f"Rendering view {i+1}/{num_views}: {scene.render.filepath}")
        bpy.ops.render.render(write_still=True)

        # --- NEW: save camera intrinsics + pose ---
        K, R, t = get_camera_K_and_extrinsics(cam, scene)
        cam_out = os.path.join(output_dir, f"view_{i:03d}_cam.npz")
        np.savez(cam_out, K=K, R=R, t=t)
        print(f"Saved camera params to {cam_out}")



def main():
    model_path, output_dir, num_views = parse_args()
    print("Blender render starting with:")
    print("  Model:", model_path)
    print("  Output dir:", output_dir)
    print("  Num views:", num_views)

    clear_scene()
    main_obj = import_model(model_path)
    print("Imported:", main_obj.name)

    cam, pivot = create_camera_and_empty(radius=3.0, elevation_deg=20.0)
    print(f"Camera: {cam.name}, Pivot: {pivot.name}")

    setup_render_settings(output_dir)
    print("Render settings configured (EXR + Position + Depth).")

    render_views(pivot, num_views, output_dir)
    print("All views rendered successfully.")


if __name__ == "__main__":
    main()
