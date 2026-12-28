#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np

def rot_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c,   -s ],
        [0.0, s,    c ],
    ], dtype=np.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transform", required=True, help="transform.json from web tool")
    ap.add_argument("--k", required=True, help="K.json used for DepthPro unprojection")
    ap.add_argument("--out", default="pose_packet_room.json")
    ap.add_argument("--model-name", default="MarbleRoom")
    ap.add_argument(
        "--axis-mode",
        choices=["blender_to_gltf_rxm90", "blender_to_gltf_rxp90", "none"],
        default="blender_to_gltf_rxm90",
        help="Pre-rotation that maps Blender-imported GLB coords -> glTF/Three coords"
    )
    args = ap.parse_args()

    T = json.loads(Path(args.transform).read_text(encoding="utf-8"))
    K = json.loads(Path(args.k).read_text(encoding="utf-8"))

    s = float(T["scale"])
    R = np.array(T["R"], dtype=np.float64)
    t = np.array(T["t"], dtype=np.float64)

    if args.axis_mode == "blender_to_gltf_rxm90":
        A = rot_x(-90.0)
    elif args.axis_mode == "blender_to_gltf_rxp90":
        A = rot_x(+90.0)
    else:
        A = np.eye(3, dtype=np.float64)

    # X_cv = s * R * (A * X_bl) + t
    R_eff = R @ A

    pose_packet = {
        "model_name": args.model_name,
        "W": int(K["width"]),
        "H": int(K["height"]),
        "K": [
            [float(K["fx"]), 0.0, float(K["cx"])],
            [0.0, float(K["fy"]), float(K["cy"])],
            [0.0, 0.0, 1.0],
        ],
        "scale_sim3": s,
        "R_sim3": R_eff.tolist(),
        "t_sim3": t.tolist(),
        "notes": {
            "mapping": "X_depth ≈ scale * R_sim3 * X_obj + t_sim3",
            "axis_mode": args.axis_mode,
            "A_pre": A.tolist(),
        }
    }

    Path(args.out).write_text(json.dumps(pose_packet, indent=2))
    print("Wrote:", args.out)
    print("axis_mode:", args.axis_mode)

if __name__ == "__main__":
    main()
