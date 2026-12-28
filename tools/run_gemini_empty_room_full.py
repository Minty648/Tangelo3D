#!/usr/bin/env python3
"""
run_gemini_empty_room_full_and_bounded.py

Generate two structural room images from a single interior photo:

1) EMPTY ROOM:
   - Removes all furniture/objects/decor/text
   - Keeps only structural surfaces: walls, floor, ceiling

2) BOUNDED ROOM:
   - Same as empty room, but ALSO tries to visually constrain the room
   - Removes or closes off visible hallways/open doorways/open-plan continuation
   - Encourages a compact, box-like room with a clear back wall

Both outputs are resized to EXACTLY match the input image resolution.

This is NOT masked inpainting; it rewrites the whole image.
"""

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations

from pathlib import Path
import os
from typing import Optional, Tuple
from io import BytesIO

from PIL import Image
from google import genai


EMPTY_ROOM_FULL_PROMPT = (
    "You are given a single interior photo.\n"
    "Task: Produce a new image of the SAME room from the SAME camera viewpoint, but COMPLETELY EMPTY.\n\n"
    "CRITICAL REQUIREMENTS:\n"
    "1) Remove EVERYTHING that is not part of the room structure.\n"
    "   - NO furniture of any kind (chairs, tables, beds, sofas, shelves, cabinets, desks).\n"
    "   - NO decor (plants, lamps, rugs, curtains, cushions, vases, mirrors).\n"
    "   - NO paintings, frames, posters, wall art, clocks, televisions, monitors.\n"
    "   - NO clutter, NO appliances, NO personal items.\n"
    "   - NO text, logos, signage, labels.\n"
    "2) The result should contain ONLY flat continuous planes:\n"
    "   - walls, floor, ceiling.\n"
    "   - surfaces should be smooth, uninterrupted, and continuous.\n"
    "3) Preserve the room’s geometry and perspective as seen from the camera.\n"
    "   Keep vanishing lines consistent and lighting/shadows plausible for a bare room.\n"
    "4) Do NOT invent new objects. Do NOT add decorations.\n"
    "5) Make it photorealistic.\n"
)

BOUNDED_ROOM_PROMPT = (
    "You are given a single interior photo.\n"
    "Task: Produce a new image of the SAME room from the SAME camera viewpoint, but COMPLETELY EMPTY "
    "AND VISUALLY BOUNDED INTO A SMALL, COMPACT ROOM.\n\n"
    "CRITICAL REQUIREMENTS:\n"
    "1) Remove EVERYTHING that is not part of the room structure.\n"
    "   - NO furniture of any kind (chairs, tables, beds, sofas, shelves, cabinets, desks).\n"
    "   - NO decor (plants, lamps, rugs, curtains, cushions, vases, mirrors).\n"
    "   - NO paintings, frames, posters, wall art, clocks, televisions, monitors.\n"
    "   - NO clutter, NO appliances, NO personal items.\n"
    "   - NO text, logos, signage, labels.\n"
    "2) The result should contain ONLY flat continuous planes:\n"
    "   - walls, floor, ceiling.\n"
    "   - surfaces should be smooth, uninterrupted, and continuous.\n"
    "3) Preserve the SAME camera viewpoint and overall perspective direction.\n"
    "   Keep vanishing lines coherent and lighting/shadows plausible.\n"
    "4) Constrain the room so it reads as a SMALL, ENCLOSED, BOX-LIKE ROOM.\n"
    "   - If the original image shows open hallways, open-plan continuation, large openings, or long corridors,\n"
    "     replace them with plain structural walls or a clear back wall.\n"
    "   - Avoid showing any continuation into distant spaces.\n"
    "   - Avoid long room depth.\n"
    "   - Prefer a compact, square or rectangular room impression.\n"
    "5) Do NOT invent new objects. Do NOT add decorations.\n"
    "6) Do NOT dramatically change the camera position.\n"
    "7) Make it photorealistic.\n"
)


def _extract_image_from_response(response) -> Optional[Image.Image]:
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


def _generate_image(
    client: genai.Client,
    model: str,
    original_image: Path,
    prompt: str,
    out_path: Path,
    extra_instructions: str = "",
) -> Optional[Path]:
    """
    Generate a single image from the original image + prompt.
    Guarantees the saved image exactly matches the input resolution.
    """
    orig = Image.open(original_image).convert("RGB")
    w, h = orig.size

    final_prompt = prompt
    if extra_instructions.strip():
        final_prompt += "\nAdditional instructions:\n" + extra_instructions.strip() + "\n"

    contents = [final_prompt, orig]

    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config={"response_modalities": ["IMAGE"]},
        )
    except Exception as e:
        print(f"Gemini API call failed for {out_path.name}: {e}")
        return None

    result_img = _extract_image_from_response(response)
    if result_img is None:
        print(f"No image returned for {out_path.name}")
        return None

    if result_img.size != (w, h):
        result_img = result_img.resize((w, h), Image.LANCZOS)

    if result_img.size != (w, h):
        raise RuntimeError(f"Resolution mismatch! Expected {(w, h)}, got {result_img.size}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_img.save(out_path)
    return out_path


def run_gemini_empty_and_bounded_room(
    original_image: Path,
    model: str,
    api_key_env: str,
    out_empty_path: Path,
    out_bounded_path: Path,
    extra_empty_instructions: str = "",
    extra_bounded_instructions: str = "",
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Generate:
      1) empty-room image
      2) bounded-room image

    Returns:
      (empty_room_path_or_none, bounded_room_path_or_none)
    """
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"{api_key_env} environment variable not set")

    client = genai.Client(api_key=api_key)

    empty_out = _generate_image(
        client=client,
        model=model,
        original_image=original_image,
        prompt=EMPTY_ROOM_FULL_PROMPT,
        out_path=out_empty_path,
        extra_instructions=extra_empty_instructions,
    )

    bounded_out = _generate_image(
        client=client,
        model=model,
        original_image=original_image,
        prompt=BOUNDED_ROOM_PROMPT,
        out_path=out_bounded_path,
        extra_instructions=extra_bounded_instructions,
    )

    return empty_out, bounded_out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--original", type=Path, required=True, help="Path to original RGB image")
    p.add_argument("--out-empty", type=Path, required=True, help="Path to output empty-room image")
    p.add_argument("--out-bounded", type=Path, required=True, help="Path to output bounded-room image")
    p.add_argument("--model", type=str, default="gemini-3-pro-image-preview")
    p.add_argument("--api-key-env", type=str, default="GEMINI_API_KEY")
    p.add_argument("--extra-empty", type=str, default="", help="Extra prompt instructions for empty-room output")
    p.add_argument("--extra-bounded", type=str, default="", help="Extra prompt instructions for bounded-room output")
    args = p.parse_args()

    empty_out, bounded_out = run_gemini_empty_and_bounded_room(
        original_image=args.original,
        model=args.model,
        api_key_env=args.api_key_env,
        out_empty_path=args.out_empty,
        out_bounded_path=args.out_bounded,
        extra_empty_instructions=args.extra_empty,
        extra_bounded_instructions=args.extra_bounded,
    )

    if empty_out is None:
        print("Empty-room generation failed.")
    else:
        print(f"Saved empty room: {empty_out}")

    if bounded_out is None:
        print("Bounded-room generation failed.")
    else:
        print(f"Saved bounded room: {bounded_out}")

    if empty_out is None and bounded_out is None:
        raise SystemExit(1)