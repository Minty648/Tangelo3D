# dino_lifting.py
# Note:
# This script was initially generated with assistance from OpenAI Codex,
# and subsequently adapted, integrated, and tested as part of this project.
# All design decisions, modifications, and final integration into the pipeline
# were carried out by the author.

import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent

DINO_DIR = PROJECT_ROOT / "models" / "dinov3"

REPO_DIR = DINO_DIR / "dinov3_official"
WEIGHTS_PATH = DINO_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
BACKBONE_NAME = "dinov3_vitb16"
FEATURE_KEY = "x_norm_patchtokens"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_IMAGE_SIZE = 256


def load_dinov3_backbone():
    import sys

    repo_str = str(REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    print(f"Loading DINOv3 backbone '{BACKBONE_NAME}' from {REPO_DIR}...")
    model = torch.hub.load(
        str(REPO_DIR),
        BACKBONE_NAME,
        source="local",
        weights=str(WEIGHTS_PATH),
    )
    model.eval()
    model.to(DEVICE)
    return model

def _preprocess_for_dinov3(rgb_np: np.ndarray, image_size: int):
    rgb = rgb_np.astype("float32")
    rgb = np.clip(rgb, 0.0, 1.0)

    rgb_chw = np.transpose(rgb, (2, 0, 1))
    img = torch.from_numpy(rgb_chw).unsqueeze(0)  # 1 x 3 x H x W

    img = F.interpolate(
        img,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )

    img = img.to(DEVICE)

    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[None, :, None, None]
    img = (img - mean) / std
    return img


def _downsample_points_to_feature_grid(points_np: np.ndarray, Hf: int, Wf: int):
    pts = torch.from_numpy(points_np.astype("float32"))  # H x W x 3
    pts = pts.permute(2, 0, 1).unsqueeze(0)             # 1 x 3 x H x W

    pts_ds = F.interpolate(
        pts,
        size=(Hf, Wf),
        mode="bilinear",
        align_corners=False,
    )

    pts_ds = pts_ds.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return pts_ds  # Hf x Wf x 3


@torch.no_grad()
def lift_single_view(data_dir: Path, view_stem: str, model, out_dir: Path, image_size: int = DEFAULT_IMAGE_SIZE):
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_np = np.load(data_dir / f"{view_stem}_rgb.npy")
    points_np = np.load(data_dir / f"{view_stem}_points.npy")

    print(f"  Loaded {view_stem}: rgb {rgb_np.shape}, points {points_np.shape}")

    img = _preprocess_for_dinov3(rgb_np, image_size)
    out = model.forward_features(img)

    if not isinstance(out, dict):
        raise RuntimeError(f"Expected dict output from forward_features, got {type(out)}")

    if FEATURE_KEY not in out:
        raise KeyError(f"FEATURE_KEY '{FEATURE_KEY}' not in model output. Keys: {list(out.keys())}")

    tokens = out[FEATURE_KEY]  # 1 x N x C
    B, N, C = tokens.shape
    assert B == 1

    hw = int(N ** 0.5)
    assert hw * hw == N, f"Patch tokens not square grid (N={N})"
    Hf, Wf = hw, hw

    feat_map = tokens.reshape(1, Hf, Wf, C).squeeze(0).cpu().numpy().astype("float32")
    points_ds = _downsample_points_to_feature_grid(points_np, Hf, Wf)

    np.save(out_dir / f"{view_stem}_feat.npy", feat_map)
    np.save(out_dir / f"{view_stem}_points_feat.npy", points_ds)

    print(f"  Saved {view_stem} features: {feat_map.shape}, points: {points_ds.shape}")
