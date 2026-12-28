# exr_dataset.py
import OpenEXR
import Imath
import numpy as np
import imageio
from pathlib import Path

RGB_CHANNELS = (
    "ViewLayer.Combined.R",
    "ViewLayer.Combined.G",
    "ViewLayer.Combined.B",
)
POSITION_CHANNELS = (
    "ViewLayer.Position.X",
    "ViewLayer.Position.Y",
    "ViewLayer.Position.Z",
)
DEPTH_CHANNEL = "ViewLayer.Depth.Z"


def _load_exr_channels(path: Path, channels):
    exr = OpenEXR.InputFile(str(path))
    header = exr.header()
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
    out = []

    for ch in channels:
        if ch not in header['channels']:
            raise KeyError(
                f"Channel '{ch}' not in {path.name}. Available: {list(header['channels'].keys())}"
            )
        raw = exr.channel(ch, FLOAT)
        arr = np.frombuffer(raw, dtype=np.float32).reshape((height, width))
        out.append(arr)

    exr.close()
    return np.stack(out, axis=-1)  # H x W x C


def process_exr_to_numpy(exr_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = exr_path.stem

    print(f"Processing {exr_path.name} ...")

    rgb = _load_exr_channels(exr_path, RGB_CHANNELS)
    rgb_clipped = np.clip(rgb, 0.0, 1.0)
    np.save(out_dir / f"{stem}_rgb.npy", rgb_clipped.astype(np.float32))

    position = _load_exr_channels(exr_path, POSITION_CHANNELS)
    np.save(out_dir / f"{stem}_points.npy", position.astype(np.float32))

    depth = _load_exr_channels(exr_path, (DEPTH_CHANNEL,))
    np.save(out_dir / f"{stem}_depth.npy", depth.astype(np.float32))

    png = (rgb_clipped * 255.0).astype(np.uint8)
    imageio.imwrite(out_dir / f"{stem}.png", png)
