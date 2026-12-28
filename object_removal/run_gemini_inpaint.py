# run_gemini_inpaint.py

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from pathlib import Path
import os
from typing import Optional
from io import BytesIO

from PIL import Image, ImageFilter
import numpy as np
import cv2
from google import genai


def _decode_gemini_image(response) -> Optional[Image.Image]:
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        if not content:
            continue

        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                try:
                    return Image.open(BytesIO(inline.data)).convert("RGB")
                except Exception as e:
                    print(f"Failed to decode image from inline_data: {e}")
    return None


def _mask_bbox(mask_np: np.ndarray):
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def run_gemini_inpaint(
    original_image: Path,
    mask_image: Path,
    prompt: str,
    model: str,
    api_key_env: str,
    out_path: Path,
) -> Optional[Path]:
    """
    Use Gemini image generation to remove the object indicated by mask_image
    from original_image.

    Strategy:
    - Expand the generation mask so Gemini repaints beyond the visible object edge.
    - Build a better hole image using OpenCV inpainting instead of flat mean fill.
    - Run Gemini on a cropped ROI around the masked object for higher effective detail.
    - Composite back using a slightly expanded mask with only very light feathering.
    """

    # ------------------------------------------------------------------
    # 1) API key / client
    # ------------------------------------------------------------------
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"{api_key_env} environment variable not set")

    client = genai.Client(api_key=api_key)

    # ------------------------------------------------------------------
    # 2) Load images
    # ------------------------------------------------------------------
    orig = Image.open(original_image).convert("RGB")
    mask = Image.open(mask_image)

    if mask.mode != "L":
        mask = mask.convert("L")

    if mask.size != orig.size:
        mask = mask.resize(orig.size, Image.NEAREST)

    orig_np = np.array(orig)
    mask_np = np.array(mask)

    # Binary mask: white = remove
    mask_bin = (mask_np > 127).astype(np.uint8) * 255

    if mask_bin.max() == 0:
        print("Mask is empty; nothing to inpaint.")
        return None

    # ------------------------------------------------------------------
    # 3) Build masks
    # ------------------------------------------------------------------
    # Make Gemini repaint clearly beyond the object's visible edge
    gen_kernel = np.ones((9, 9), np.uint8)
    gen_mask_np = cv2.dilate(mask_bin, gen_kernel, iterations=2)

    # Final replacement mask: slightly smaller than generation mask, but
    # still larger than original so we don't keep a halo.
    comp_kernel = np.ones((7, 7), np.uint8)
    comp_mask_np = cv2.dilate(mask_bin, comp_kernel, iterations=2)

    # Tiny feather only — too much feather brings the old edge back
    comp_mask_img = Image.fromarray(comp_mask_np).filter(ImageFilter.GaussianBlur(radius=1.0))

    # ------------------------------------------------------------------
    # 4) Build a better "hole" image
    # ------------------------------------------------------------------
    # Instead of filling with a flat average colour, use OpenCV inpainting
    # to create a more natural seed that does not preserve the silhouette.
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    hole_bgr = cv2.inpaint(orig_bgr, gen_mask_np, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    hole_rgb = cv2.cvtColor(hole_bgr, cv2.COLOR_BGR2RGB)
    hole_img_full = Image.fromarray(hole_rgb)

    # ------------------------------------------------------------------
    # 5) Crop ROI around the object
    # ------------------------------------------------------------------
    bbox = _mask_bbox(gen_mask_np)
    if bbox is None:
        return None

    x0, y0, x1, y1 = bbox
    pad = 96

    left = max(0, x0 - pad)
    top = max(0, y0 - pad)
    right = min(orig.width, x1 + pad + 1)
    bottom = min(orig.height, y1 + pad + 1)

    hole_crop = hole_img_full.crop((left, top, right, bottom))
    gen_mask_crop = Image.fromarray(gen_mask_np).crop((left, top, right, bottom))

    # ------------------------------------------------------------------
    # 6) Prompt
    # ------------------------------------------------------------------
    full_prompt = (
        "You are performing high-quality object removal on an interior photograph.\n\n"
        "Input 1: a room image where the target object area has already been removed/blanked.\n"
        "Input 2: a black-and-white mask where white marks the region that must be regenerated.\n\n"
        "Goal:\n"
        "Remove only the masked foreground object and realistically reconstruct everything "
        "that would have been visible behind it.\n\n"

        "Hard rules:\n"
        "- Do NOT recreate the removed foreground object.\n"
        "- Do NOT introduce objects that are not already present in the surrounding image.\n"
        "- IMPORTANT: Existing objects that are partially visible around the edge of the mask "
        "must be continued naturally into the masked region if their geometry indicates that "
        "they extend behind the removed foreground object.\n"
        "- Completing a partially occluded existing object is REQUIRED and is NOT considered "
        "adding a new object.\n"
        "- Use the visible portions of partially occluded objects to infer their shape, "
        "position, scale, material, colour, texture, and continuation behind the removed object.\n"
        "- Do NOT replace a partially occluded existing object with wall, floor, table, or "
        "other background if that object should geometrically continue behind the mask.\n"
        "- Do NOT add unrelated bottles, cups, plates, vases, decorations, furniture, "
        "handles, wires, text, or shapes.\n"
        "- Continue walls, floors, tables, rugs, and background textures naturally only where "
        "they would actually be visible behind the removed object.\n"
        "- Keep all unmasked surrounding content and the overall scene layout unchanged.\n"
        "- Match perspective, lighting, texture, materials, and shadows.\n"
        "- Avoid visible outlines, halos, seams, or remnants of the removed object.\n\n"
        + prompt
    )

    contents = [
        full_prompt,
        hole_crop,
        gen_mask_crop,
    ]

    # ------------------------------------------------------------------
    # 7) Gemini call
    # ------------------------------------------------------------------
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config={
                "response_modalities": ["IMAGE"],
            },
        )
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        return None

    result_crop = _decode_gemini_image(response)
    if result_crop is None:
        print("Gemini returned no image.")
        return None

    # Ensure crop size matches ROI
    roi_w = right - left
    roi_h = bottom - top
    if result_crop.size != (roi_w, roi_h):
        result_crop = result_crop.resize((roi_w, roi_h), Image.LANCZOS)

    # ------------------------------------------------------------------
    # 8) Paste crop back into full-size generated image
    # ------------------------------------------------------------------
    result_full = orig.copy()
    result_full.paste(result_crop, (left, top))

    # ------------------------------------------------------------------
    # 9) Final composite
    # ------------------------------------------------------------------
    # Replace a slightly expanded region from Gemini output so the old edge
    # doesn't survive. Use only a very light feather.
    composite = Image.composite(result_full, orig, comp_mask_img)

    # ------------------------------------------------------------------
    # 10) Save
    # ------------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(out_path)
    return out_path