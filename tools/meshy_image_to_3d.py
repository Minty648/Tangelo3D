import argparse
import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import requests

"""
Create 3D models from edited images using Meshy Image-to-3D API.

Features
- Accepts one or more images (local paths or URLs).
- For local files, encodes them as base64 data URIs and sends via JSON.
- Starts an image-to-3D task per image and polls until completion.
- Downloads the generated model file (e.g., .glb) to an output folder.
- Writes a manifest JSON summarizing all tasks and outputs.

API
- POST https://api.meshy.ai/openapi/v1/image-to-3d
  Body: { "image_url": "<URL or data URI>", "enable_pbr": true, ... }
- GET  https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}
"""

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

# Base Meshy endpoint
DEFAULT_BASE_URL = "https://api.meshy.ai"

# Optional: paste your Meshy API key here if you want to hard-code it
# (leave as "" to use --api-key or MESHY_API_KEY instead)
HARDCODED_API_KEY = ""


def _auth_headers(api_key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


def _local_image_to_data_uri(image_path: str) -> str:
    """Convert a local image file into a data:image/...;base64,... URI."""
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/png"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def start_image_to_3d(base_url: str, api_key: str, image: str, is_url: bool, **params) -> str:
    """
    Start a Meshy Image-to-3D task.

    - If is_url=True, image is used directly as image_url.
    - If is_url=False, image is treated as a local path and converted to a data URI.
    - Returns the task_id returned by Meshy.
    """
    endpoint = base_url.rstrip("/") + "/openapi/v1/image-to-3d"

    if is_url:
        image_url = image
    else:
        image_url = _local_image_to_data_uri(image)

    payload: Dict[str, object] = {
        "image_url": image_url,
    }

    # Only pass parameters Meshy actually understands (extend as needed).
    if "enable_pbr" in params:
        payload["enable_pbr"] = bool(params["enable_pbr"])

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    r = requests.post(endpoint, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    # Meshy typically returns: { "result": "<task_id>" }
    task_id = data.get("result") or data.get("id")
    if not task_id:
        raise RuntimeError(f"Unexpected response from Meshy: {data}")
    return str(task_id)


def get_task(base_url: str, api_key: str, task_id: str) -> Dict:
    """
    Get the status/details of a Meshy Image-to-3D task.

    - GET /openapi/v1/image-to-3d/{task_id}
    """
    endpoint = base_url.rstrip("/") + f"/openapi/v1/image-to-3d/{task_id}"
    r = requests.get(endpoint, headers=_auth_headers(api_key), timeout=30)
    r.raise_for_status()
    return r.json()


def parse_result_file(task: Dict, preferred_format: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract (download_url, detected_format) from a Meshy task response.

    Meshy typically returns something like:
    {
      "id": "...",
      "status": "succeeded",
      "model_urls": {
        "glb": "https://assets.meshy.ai/... .glb?Expires=...",
        "fbx": "...",
        "obj": "...",
        "usdz": "...",
        "pre_remeshed_glb": "..."
      },
      ...
    }
    """
    container = task.get("result") or task.get("data") or task
    model_urls = container.get("model_urls") or {}

    candidates: List[Optional[str]] = []

    fmt = preferred_format.lower()
    if fmt == "glb":
        candidates.append(model_urls.get("glb"))
    elif fmt == "obj":
        candidates.append(model_urls.get("obj"))
    elif fmt == "fbx":
        candidates.append(model_urls.get("fbx"))

    # Fallbacks – if requested format missing, try something else
    candidates += [
        model_urls.get("glb"),
        model_urls.get("fbx"),
        model_urls.get("obj"),
    ]

    for url in candidates:
        if isinstance(url, str) and url.startswith("http"):
            lowered = url.lower()
            ext = None
            for e in (".glb", ".obj", ".fbx", ".usdz"):
                if e in lowered:
                    ext = e
                    break
            return url, (ext or f".{preferred_format}").lstrip(".")

    return None, None


def download_file(url: str, out_path: Path, api_key: Optional[str] = None) -> None:
    """
    Download a file from a (likely pre-signed) URL.

    Meshy model URLs are generally public pre-signed URLs and do not
    require Authorization, but api_key is accepted for compatibility.
    """
    headers: Dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    with requests.get(url, headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def main() -> None:
    p = argparse.ArgumentParser(description="Create 3D models from edited images using Meshy Image-to-3D API")
    p.add_argument("images", nargs="+", help="List of images (paths or URLs)")
    p.add_argument("--out-dir", required=True, help="Output directory for models and manifest")
    p.add_argument(
        "--api-key",
        default=os.getenv("MESHY_API_KEY", ""),
        help="Meshy API key (or set MESHY_API_KEY)",
    )
    p.add_argument(
        "--base-url",
        default=os.getenv("MESHY_BASE_URL", DEFAULT_BASE_URL),
        help="Meshy API base URL",
    )
    p.add_argument("--poll-interval", type=float, default=10.0, help="Seconds between status polls")
    p.add_argument("--timeout", type=int, default=3600, help="Max seconds to wait per task")
    p.add_argument(
        "--format",
        default="glb",
        choices=["glb", "obj", "fbx"],
        help="Preferred output format to save",
    )
    # Optional model params (Meshy-specific / safe defaults)
    p.add_argument(
        "--texture-size",
        type=int,
        default=2048,
        help="Texture size hint (currently not sent to Meshy, but stored in manifest)",
    )
    p.add_argument(
        "--enable-pbr",
        action="store_true",
        help="Request PBR materials from Meshy (enable_pbr=true)",
    )

    args = p.parse_args()

    # Allow a hard-coded key to override missing CLI/env values
    if not args.api_key and HARDCODED_API_KEY:
        args.api_key = HARDCODED_API_KEY

    if not args.api_key:
        raise SystemExit("Missing API key. Provide --api-key, set MESHY_API_KEY, or configure HARDCODED_API_KEY.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, object] = {
        "base_url": args.base_url,
        "format": args.format,
        "texture_size": args.texture_size,
        "enable_pbr": bool(args.enable_pbr),
        "items": [],
    }

    for img in args.images:
        is_url = img.lower().startswith("http://") or img.lower().startswith("https://")
        print(f"Submitting image-to-3D task for: {img}")
        try:
            task_id = start_image_to_3d(
                args.base_url,
                args.api_key,
                img,
                is_url,
                enable_pbr=args.enable_pbr,
            )
        except Exception as e:
            print(f"Failed to start task for {img}: {e}")
            manifest["items"].append({"image": img, "status": "failed_to_start", "error": str(e)})
            continue

        print(f"Task started: {task_id}")
        t0 = time.time()
        last_status: Optional[str] = None

        while True:
            if time.time() - t0 > args.timeout:
                print(f"Timed out waiting for task {task_id}")
                manifest["items"].append({"image": img, "task_id": task_id, "status": "timeout"})
                break

            try:
                task = get_task(args.base_url, args.api_key, task_id)
            except Exception as e:
                print(f"Error fetching status for {task_id}: {e}")
                time.sleep(args.poll_interval)
                continue

            status = (task.get("status") or task.get("state") or "").lower()
            if status != last_status:
                print(f"Status [{task_id}]: {status}")
                last_status = status

            if status in {"succeeded", "completed", "finished", "done"}:
                url, fmt = parse_result_file(task, args.format)
                if not url:
                    print(f"No download URL found for task {task_id}")
                    manifest["items"].append(
                        {
                            "image": img,
                            "task_id": task_id,
                            "status": status,
                            "error": "no_download_url",
                        }
                    )
                    break

                # Build filename
                base_name = Path(img).stem if not is_url else Path(img.split("?")[0]).stem
                out_path = out_dir / f"{base_name}_{task_id}.{fmt}"
                try:
                    download_file(url, out_path)
                    print(f"Downloaded model to: {out_path}")
                    manifest["items"].append(
                        {
                            "image": img,
                            "task_id": task_id,
                            "status": status,
                            "model_url": url,
                            "file": str(out_path),
                            "format": fmt,
                        }
                    )
                except Exception as e:
                    print(f"Failed to download model for task {task_id}: {e}")
                    manifest["items"].append(
                        {
                            "image": img,
                            "task_id": task_id,
                            "status": status,
                            "error": str(e),
                        }
                    )
                break

            elif status in {"failed", "error", "canceled", "cancelled"}:
                msg = task.get("message") or task.get("error") or "unknown"
                print(f"Task {task_id} failed: {msg}")
                manifest["items"].append(
                    {
                        "image": img,
                        "task_id": task_id,
                        "status": status,
                        "error": msg,
                    }
                )
                break

            time.sleep(args.poll_interval)

    # Save manifest
    manifest_path = out_dir / "meshy_manifest.json"
    manifest_path.write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
