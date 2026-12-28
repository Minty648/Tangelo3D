#!/usr/bin/env python3
"""
marble_room_from_image.py

End-to-end:
- Upload one or more local room photos to World Labs (Marble) via media-assets:prepare_upload
- Generate a world from either:
    * a single image   -> world_prompt.type = "image"
    * multiple images  -> world_prompt.type = "multi-image"
- Poll operation until done
- Fetch latest world
- Download:
    - collider mesh GLB (assets.mesh.collider_mesh_url)
    - splats (assets.splats.spz_urls.*) e.g. full_res / 500k / 100k if present

NOTE:
The Marble UI supports "High-quality mesh (GLB)" offline export, but the public API
responses currently only show collider_mesh_url + splats. (So HQ mesh download
is not automated here.)
"""
#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import mimetypes

import requests


API_BASE = "https://api.worldlabs.ai/marble/v1"


def _hdr(api_key: str) -> Dict[str, str]:
    return {"WLT-Api-Key": api_key}


def _post_json(url: str, api_key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(
        url,
        headers={**_hdr(api_key), "Content-Type": "application/json"},
        json=body,
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def _get_json(url: str, api_key: str) -> Dict[str, Any]:
    r = requests.get(url, headers=_hdr(api_key), timeout=120)
    r.raise_for_status()
    return r.json()


def _put_bytes(
    url: str,
    data: bytes,
    content_type: str,
    extra_headers: Optional[Dict[str, str]] = None,
) -> None:
    headers = {"Content-Type": content_type}
    if extra_headers:
        headers.update(extra_headers)
    r = requests.put(url, headers=headers, data=data, timeout=300)
    r.raise_for_status()


def prepare_upload(api_key: str, file_path: Path) -> Dict[str, Any]:
    ext = file_path.suffix.lower().lstrip(".") or "jpg"
    body = {
        "file_name": file_path.name,
        "kind": "image",
        "extension": ext,
    }
    return _post_json(f"{API_BASE}/media-assets:prepare_upload", api_key, body)


def _extract_media_asset_id(prep: Dict[str, Any]) -> str:
    media_asset = prep.get("media_asset") or {}
    media_asset_id = (
        media_asset.get("id")
        or media_asset.get("media_asset_id")
        or prep.get("media_asset_id")
    )
    if not media_asset_id:
        raise RuntimeError(
            f"Could not find media_asset_id in prepare_upload response:\n"
            f"{json.dumps(prep, indent=2)[:2000]}"
        )
    return str(media_asset_id)


def upload_local_image(api_key: str, img_path: Path) -> str:
    prep = prepare_upload(api_key, img_path)

    upload_info = prep.get("upload_info") or {}
    upload_url = upload_info.get("upload_url")
    required_headers = upload_info.get("required_headers") or {}
    upload_method = str(upload_info.get("upload_method", "PUT")).upper()

    media_asset_id = _extract_media_asset_id(prep)

    if not upload_url:
        raise RuntimeError(
            f"Missing upload_url in prepare_upload response:\n"
            f"{json.dumps(prep, indent=2)[:2000]}"
        )

    if upload_method != "PUT":
        raise RuntimeError(
            f"Unexpected upload_method={upload_method}. Response:\n"
            f"{json.dumps(prep, indent=2)[:2000]}"
        )

    data = img_path.read_bytes()
    ctype = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
    _put_bytes(upload_url, data, ctype, extra_headers=required_headers)

    return media_asset_id


def generate_world_from_single_image(
    api_key: str,
    media_asset_id: str,
    *,
    display_name: str,
    model: str,
    text_prompt: str = "",
    is_pano: bool = False,
) -> Dict[str, Any]:
    world_prompt: Dict[str, Any] = {
        "type": "image",
        "image_prompt": {
            "source": "media_asset",
            "media_asset_id": media_asset_id,
            "is_pano": bool(is_pano),
        },
    }
    if text_prompt.strip():
        world_prompt["text_prompt"] = text_prompt.strip()

    body = {
        "display_name": display_name,
        "model": model,
        "world_prompt": world_prompt,
    }
    return _post_json(f"{API_BASE}/worlds:generate", api_key, body)


def generate_world_from_multi_image(
    api_key: str,
    media_asset_ids: List[str],
    *,
    display_name: str,
    model: str,
    text_prompt: str = "",
) -> Dict[str, Any]:
    if len(media_asset_ids) < 2:
        raise ValueError("generate_world_from_multi_image requires at least 2 media_asset_ids")

    # For your use case these are not true different camera views,
    # so keep the azimuths very close rather than pretending front/back.
    multi_items: List[Dict[str, Any]] = []
    for i, media_asset_id in enumerate(media_asset_ids):
        multi_items.append({
            "azimuth": i * 5,
            "content": {
                "source": "media_asset",
                "media_asset_id": media_asset_id,
            },
        })

    world_prompt: Dict[str, Any] = {
        "type": "multi-image",
        "multi_image_prompt": multi_items,
    }
    if text_prompt.strip():
        world_prompt["text_prompt"] = text_prompt.strip()

    body = {
        "display_name": display_name,
        "model": model,
        "world_prompt": world_prompt,
    }
    return _post_json(f"{API_BASE}/worlds:generate", api_key, body)


def poll_operation(
    api_key: str,
    operation_id: str,
    *,
    poll_s: float = 5.0,
    timeout_s: float = 60 * 30,
) -> Dict[str, Any]:
    t0 = time.time()
    last_msg = None

    while True:
        op = _get_json(f"{API_BASE}/operations/{operation_id}", api_key)

        done = bool(op.get("done", False))
        meta = op.get("metadata") or {}
        state = meta.get("state") or meta.get("status") or ("DONE" if done else "RUNNING")

        elapsed = time.time() - t0
        msg = f"[MARBLE] op={operation_id} state={state} elapsed={elapsed:.1f}s"
        if msg != last_msg:
            print(msg)
            last_msg = msg

        if done:
            return op

        if elapsed > timeout_s:
            raise TimeoutError(f"Operation timed out after {timeout_s}s: {operation_id}")

        time.sleep(poll_s)


def get_world(api_key: str, world_id: str) -> Dict[str, Any]:
    return _get_json(f"{API_BASE}/worlds/{world_id}", api_key)


def download_file(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _resolve_input_images(image_args: List[str]) -> List[Path]:
    images = [Path(p).expanduser().resolve() for p in image_args]
    if not images:
        raise RuntimeError("No --image arguments supplied")
    for p in images:
        if not p.exists():
            raise FileNotFoundError(p)
    return images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--image",
        action="append",
        required=True,
        help="Input room image(s). Pass --image multiple times for multi-image Marble input.",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory to save downloads + manifest")
    ap.add_argument("--api-key-env", default="WLT_API_KEY", help="Env var containing World Labs API key")
    ap.add_argument("--display-name", default="RoomFromPhoto", help="World display name")
    ap.add_argument("--model", default="Marble 0.1-plus", help="Model name (e.g. Marble 0.1-mini / Marble 0.1-plus)")
    ap.add_argument("--text-prompt", default="An empty indoor room.", help="Optional text prompt to steer generation")
    ap.add_argument("--is-pano", action="store_true", help="Set if your single input image is an equirect panorama")
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--timeout-s", type=float, default=60 * 30)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key. Set env var {args.api_key_env}.")

    image_paths = _resolve_input_images(args.image)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Upload all images
    media_asset_ids: List[str] = []
    uploaded_images: List[str] = []

    for img_path in image_paths:
        print(f"[MARBLE] Uploading image: {img_path}")
        media_asset_id = upload_local_image(api_key, img_path)
        media_asset_ids.append(media_asset_id)
        uploaded_images.append(str(img_path))

    # 2) Generate world from single or multi image
    if len(media_asset_ids) == 1:
        gen = generate_world_from_single_image(
            api_key,
            media_asset_ids[0],
            display_name=args.display_name,
            model=args.model,
            text_prompt=args.text_prompt,
            is_pano=args.is_pano,
        )
        generation_mode = "single-image"
    else:
        if args.is_pano:
            print("[MARBLE] Warning: --is-pano is ignored for multi-image generation.")
        gen = generate_world_from_multi_image(
            api_key,
            media_asset_ids,
            display_name=args.display_name,
            model=args.model,
            text_prompt=args.text_prompt,
        )
        generation_mode = "multi-image"

    operation_id = gen.get("operation_id") or gen.get("id")
    if not operation_id:
        raise RuntimeError(f"Unexpected generate response: {json.dumps(gen, indent=2)[:2000]}")

    # 3) Poll operation
    op = poll_operation(api_key, str(operation_id), poll_s=args.poll_s, timeout_s=args.timeout_s)

    if op.get("error"):
        raise RuntimeError(f"World generation failed: {json.dumps(op.get('error'), indent=2)}")

    # 4) Find world_id
    world_id = None
    if isinstance(op.get("metadata"), dict):
        world_id = op["metadata"].get("world_id")
    if not world_id and isinstance(op.get("response"), dict):
        world_id = op["response"].get("id") or op["response"].get("world_id")
    if not world_id:
        raise RuntimeError(f"Could not find world_id in operation: {json.dumps(op, indent=2)[:2000]}")

    # 5) Fetch latest world
    world = get_world(api_key, str(world_id))

    # 6) Pull asset URLs
    assets = world.get("assets") or {}
    mesh = assets.get("mesh") or {}
    splats = assets.get("splats") or {}
    spz_urls = splats.get("spz_urls") or {}

    collider_url = mesh.get("collider_mesh_url", "")

    manifest: Dict[str, Any] = {
        "world_id": world.get("world_id") or world.get("id") or world_id,
        "world_marble_url": world.get("world_marble_url", ""),
        "generation_mode": generation_mode,
        "input_images": uploaded_images,
        "media_asset_ids": media_asset_ids,
        "collider_mesh_url": collider_url,
        "spz_urls": spz_urls,
        "notes": {
            "hq_mesh_via_ui": "High-quality mesh export is an offline export in the Marble UI; API currently exposes collider_mesh_url + splats."
        },
    }

    # 7) Download collider + splats
    downloads: Dict[str, str] = {}

    if collider_url:
        collider_path = out_dir / "room_collider.glb"
        download_file(collider_url, collider_path)
        downloads["room_collider_glb"] = str(collider_path)
    else:
        downloads["room_collider_glb"] = ""

    for key in ["full_res", "500k", "100k"]:
        url = spz_urls.get(key)
        if url:
            p = out_dir / f"room_splat_{key}.spz"
            download_file(url, p)
            downloads[f"splat_spz_{key}"] = str(p)

    manifest["downloads"] = downloads

    manifest_path = out_dir / "marble_room_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()