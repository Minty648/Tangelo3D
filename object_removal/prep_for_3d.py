# prep_for_3d.py


from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageOps, ImageFilter

#Takes an image and processes it to be used for 3D Modelling 
def process_image(src: Path, dst_stem: Path, *,
                  bg: str, size_mode: str, size: int, max_size: int, pad: int,
                  out_format: str, quality: int, subsample: int, lossless: int, sharpen: float) -> Path | None:
    """
    Returns the actual output path written, or None on failure.
    """

    #Opening the image and ensuring that every pixel has transparency info. 
    try:
        img = Image.open(src).convert("RGBA")
    except Exception as e:
        print(f"Open failed {src.name}: {e}")
        return None

    arr = np.array(img)  # (H, W, 4) 4 is the number of channels. RGBA
    #Just checking to see if number of dimensions is 3 and channels 4
    if arr.ndim != 3 or arr.shape[2] != 4:
        print(f"Not RGBA {src.name}")
        return None
    
    #Using this allows to keep first three dimensions as are, then the 3 means taking [0] to [3] of the last dimension
    rgb   = arr[..., :3].astype(np.float32)

    # Taking alpha channel and converts to 0.0-0.1 by dividing by 255 as alpha usually between 0 and 255. Makes ghosting at edges and then add back into RGBA
    alpha = arr[..., 3].astype(np.float32) / 255.0
    #Checks less than 0.01 and if true sets to 0. This just helps to clean it up.
    alpha[alpha < 0.01] = 0.0
    #Changes for H,W to H,W,1 as need to be same shape as RGB for blending.
    alpha3 = alpha[:, :, None]

    # Composite onto solid BG 
    #Choosing background colour
    bg_val = {"white": 255, "gray": 200, "black": 0}[bg]
    #This creates the background image
    bg_rgb = np.full_like(rgb, bg_val, dtype=np.float32)

    #Compositing the object onto the background. The formula is final colour = object colour x alpha + background colour * (1- alpha). This provides good smoothing by blending background and picture.
    comp = (rgb * alpha3 + bg_rgb * (1.0 - alpha3)).clip(0, 255).astype(np.uint8)
    #Converting back to pillow image
    comp_img = Image.fromarray(comp, "RGB")

    # Cropping by ALPHA bbox so tiny objects get big
    # This finds all pixels where alpha is 0.05 or more, and stores in 2 arrays. Row and Column positions.
    ys, xs = np.where(alpha > 0.05)
    if ys.size == 0 or xs.size == 0:
        # no visible object; just center whole image on square
        s0 = max(comp_img.width, comp_img.height)
        canvas = Image.new("RGB", (s0, s0), color=(bg_val, bg_val, bg_val))
        canvas.paste(comp_img, ((s0 - comp_img.width)//2, (s0 - comp_img.height)//2))
        out = canvas
    else:
        #Finding the bounding box of the object
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        #Getting image height and width
        h, w = alpha.shape
        #Adding extra space around the cropped object
        margin = max(pad, int(0.02 * max(h, w)))  # >= pad px & at least 2%
        #Expanding the bounding box with the margin
        y0 = max(0, y0 - margin); y1 = min(h - 1, y1 + margin)
        x0 = max(0, x0 - margin); x1 = min(w - 1, x1 + margin)

        cropped = comp_img.crop((x0, y0, x1 + 1, y1 + 1))

        # make square canvas
        cw, ch = cropped.size
        s_long = max(cw, ch)
        canvas = Image.new("RGB", (s_long, s_long), color=(bg_val, bg_val, bg_val))
        canvas.paste(cropped, ((s_long - cw)//2, (s_long - ch)//2))

        # Scale so object fills ~90% of final side
        obj_w = x1 - x0 + 1
        obj_h = y1 - y0 + 1
        obj_long = max(obj_w, obj_h)
        target_fill = 0.90

        if size_mode == "fixed":
            target_side = size
        elif size_mode == "max":
            target_side = min(max_size, s_long if s_long <= max_size else max_size)
        else:  # keep
            target_side = s_long

        scale_needed = (target_fill * target_side) / max(obj_long, 1e-6)
        new_side = int(round(s_long * scale_needed))
        new_side = max(64, min(4096, new_side))  # sane clamp
        out = canvas.resize((new_side, new_side), Image.LANCZOS)

    if sharpen > 0:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=int(sharpen*100), threshold=1))

    # Ensure output dir exists and write
    dst_stem.parent.mkdir(parents=True, exist_ok=True)
    fmt = out_format.lower()
    if fmt == "png":
        out_path = dst_stem.with_suffix(".png")
        out.save(out_path, optimize=True, compress_level=3)
    elif fmt == "webp":
        out_path = dst_stem.with_suffix(".webp")
        out.save(out_path, lossless=bool(lossless), quality=quality, method=6)
    else:
        out_path = dst_stem.with_suffix(".jpg")
        out.save(out_path, quality=quality, subsampling=subsample, optimize=True, progressive=False)

    print(f" {src.name} → {out_path.name}")
    return out_path

def main():
    ap = argparse.ArgumentParser(description="Prepare cut-out PNGs for 2D→3D by removing alpha, cropping by mask, and scaling.")
    ap.add_argument("--input", required=True, help="Folder containing cut-out images (PNG/JPG)")
    ap.add_argument("--output", required=True, help="Folder to write prepared files")
    ap.add_argument("--bg", default="white", choices=["white", "gray", "black"])
    ap.add_argument("--size-mode", default="max", choices=["fixed", "max", "keep"],
                    help="fixed: force to --size; max: cap longest side at --max-size; keep: no extra resize")
    ap.add_argument("--size", type=int, default=1024, help="Used for size-mode=fixed")
    ap.add_argument("--max-size", type=int, default=1536, help="Used for size-mode=max")
    ap.add_argument("--pad", type=int, default=32, help="Extra pixels around alpha-crop")
    ap.add_argument("--format", default="png", choices=["png", "jpg", "webp"])
    ap.add_argument("--quality", type=int, default=98, help="JPEG/WebP quality")
    ap.add_argument("--subsample", type=int, default=0, help="JPEG subsampling (0=4:4:4 best)")
    ap.add_argument("--lossless", type=int, default=1, help="WebP lossless flag")
    ap.add_argument("--sharpen", type=float, default=0.3, help="Unsharp amount (0 to disable)")
    args = ap.parse_args()

    src_dir = Path(args.input)
    dst_dir = Path(args.output)

    if not src_dir.exists():
        print(f" Input folder not found: {src_dir}")
        return

    imgs = sorted([
        p for p in src_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        and "overlay" not in p.stem.lower()
        and "mask" not in p.stem.lower()
    ])

    if not imgs:
        print(f"No images found in {src_dir}")
        return

    written = 0
    for src in imgs:
        dst_stem = dst_dir / f"{src.stem}_3dsrc"
        outp = process_image(
            src, dst_stem,
            bg=args.bg, size_mode=args.size_mode, size=args.size,
            max_size=args.max_size, pad=args.pad,
            out_format=args.format, quality=args.quality,
            subsample=args.subsample, lossless=args.lossless, sharpen=args.sharpen
        )
        if outp:
            written += 1

    print(f"\nDone. Wrote {written} file(s) to: {dst_dir}")

if __name__ == "__main__":
    main()
