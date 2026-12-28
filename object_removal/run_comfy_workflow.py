# run_comfy_workflow.py

#Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.

from __future__ import annotations
import json
import time
from pathlib import Path
import shutil
import requests

# ---------- Upload helpers ----------
def comfy_upload_image(comfy_url: str, path: Path) -> str:
    """Upload an image to ComfyUI's input/ folder via API and return the server-side name."""
    with open(path, "rb") as f:
        r = requests.post(
            f"{comfy_url}/upload/image",
            files={"image": (path.name, f, "application/octet-stream")},
            data={"overwrite": "true"},
            timeout=60,
        )
    r.raise_for_status()
    data = r.json()
    if isinstance(data, list) and data:
        return data[0].get("name", path.name)
    if isinstance(data, dict) and "name" in data:
        return data["name"]
    return path.name


# ---------- Workflow loader ----------
def _is_api_prompt(obj: dict) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    node_like = [v for v in obj.values() if isinstance(v, dict) and "class_type" in v and "inputs" in v]
    return len(node_like) >= 1


def _extract_prompt_from_file(path: Path) -> dict:
    wf = json.loads(path.read_text(encoding="utf-8"))
    if _is_api_prompt(wf):
        return wf
    if isinstance(wf, dict) and "prompt" in wf and _is_api_prompt(wf["prompt"]):
        return wf["prompt"]
    if isinstance(wf, dict) and isinstance(wf.get("nodes"), list):
        raise ValueError(
            f"Workflow {path} is a Canvas/Editor workflow. In ComfyUI, use File → Save (API prompt)."
        )
    raise ValueError(f"Unrecognized workflow structure in {path}")


# ---------- Node patcher ----------
def patch_workflow_images(
    workflow: dict,
    image_filename: str,
    mask_filename: str | None = None,
    image_node_id: str | None = None,
    mask_node_id: str | None = None,
):
    """Patch the workflow JSON to insert the image and mask into specific LoadImage nodes."""
    ok_img, ok_mask = False, False
    used_img_id, used_mask_id = None, None

    # If explicit node IDs given
    if image_node_id and image_node_id in workflow:
        node = workflow[image_node_id]
        if "LoadImage" in node.get("class_type", ""):
            node["inputs"]["image"] = image_filename
            ok_img, used_img_id = True, image_node_id

    if mask_node_id and mask_node_id in workflow:
        node = workflow[mask_node_id]
        if "LoadImage" in node.get("class_type", ""):
            node["inputs"]["image"] = mask_filename
            ok_mask, used_mask_id = True, mask_node_id

    # Fallback: autodetect
    if not ok_img or (mask_filename and not ok_mask):
        for node_id, node in workflow.items():
            if not isinstance(node, dict):
                continue
            ctype = node.get("class_type", "")
            if "LoadImage" in ctype:
                if not ok_img:
                    node["inputs"]["image"] = image_filename
                    ok_img, used_img_id = True, node_id
                elif mask_filename and not ok_mask:
                    node["inputs"]["image"] = mask_filename
                    ok_mask, used_mask_id = True, node_id
                if ok_img and (ok_mask or not mask_filename):
                    break

    return ok_img, ok_mask, used_img_id, used_mask_id


# ---------- Main runner ----------
def run_comfy_workflow(
    workflow_json: Path,
    original_image: Path,
    background_image: Path | None = None,
    comfy_url: str = "http://127.0.0.1:8188",
    poll_interval: float = 2.0,
    image_node_id: str | None = None,
    mask_node_id: str | None = None,
    # NEW:
    comfy_output_dir: Path | None = None,   # Where Comfy actually writes files (usually ComfyUI/output)
    save_dir: Path | None = None,           # If provided, copy results here and return those paths
    max_wait_for_files: float = 10.0,       # seconds to wait for disk to flush images
) -> list[Path]:
    """
    Run a ComfyUI API workflow with your original and optional background/mask images.
    Returns a list of output image Paths. If save_dir is given, copies results there and
    returns the copied file paths.
    """
    print("\n=== Running ComfyUI Inpainting Workflow ===")

    # Upload images
    server_orig = comfy_upload_image(comfy_url, original_image)
    server_mask = None
    if background_image is not None:
        server_mask = comfy_upload_image(comfy_url, background_image)
    print(f"[UPLOAD] Original → {server_orig}" + (f", Mask/Background → {server_mask}" if server_mask else ""))

    # Load & patch workflow
    wf = _extract_prompt_from_file(workflow_json)
    ok_img, ok_mask, used_img_id, used_mask_id = patch_workflow_images(
        wf,
        image_filename=server_orig,
        mask_filename=server_mask,
        image_node_id=image_node_id,
        mask_node_id=mask_node_id,
    )

    if not ok_img:
        raise RuntimeError("❌ No LoadImage node found to patch the main image.")
    if server_mask and not ok_mask:
        print("[WARN] No mask/background loader found; running with only the original image.")

    print(f"[PATCH] Original image injected into node {used_img_id}")
    if server_mask:
        print(f"[PATCH] Mask/background image injected into node {used_mask_id}")

    # Submit workflow
    payload = {"prompt": wf}
    r = requests.post(f"{comfy_url}/prompt", json=payload, timeout=60)
    r.raise_for_status()
    prompt_id = r.json().get("prompt_id")
    if not prompt_id:
        raise RuntimeError("No prompt_id returned from ComfyUI.")
    print(f"[PROMPT] Submitted to ComfyUI (ID: {prompt_id})")

    # Poll until complete
    while True:
        time.sleep(poll_interval)
        s = requests.get(f"{comfy_url}/history/{prompt_id}", timeout=30)
        if s.status_code != 200:
            continue
        data = s.json().get(prompt_id, {})
        if data.get("status", {}).get("completed"):
            outputs = data.get("outputs", {})
            break

    # Collect filenames (handle both legacy and 'subfolder' style)
    out_paths: list[Path] = []
    for o in outputs.values():
        for f in o.get("images", []):
            fname = f.get("filename")
            subfolder = f.get("subfolder", "")
            if not fname:
                continue
            # Figure out where Comfy wrote the file
            if comfy_output_dir:
                candidate = (Path(comfy_output_dir) / subfolder / fname) if subfolder else (Path(comfy_output_dir) / fname)
            else:
                # Fallback to standard relative
                base = Path("ComfyUI/output")
                candidate = (base / subfolder / fname) if subfolder else (base / fname)
            out_paths.append(candidate)

    # Optionally wait a moment until files exist (avoid race)
    deadline = time.time() + max_wait_for_files
    while time.time() < deadline:
        if all(p.exists() for p in out_paths):
            break
        time.sleep(0.2)

    print(f"[DONE] Workflow finished with {len(out_paths)} outputs.")

    # Optionally copy into save_dir and return those paths
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        copied: list[Path] = []
        for i, p in enumerate(out_paths, start=1):
            if not p.exists():
                # Skip missing; Comfy might have produced fewer than expected
                continue
            dst = save_dir / (p.name if len(out_paths) == 1 else f"{i:02d}_{p.name}")
            if p.resolve() != dst.resolve():
                shutil.copy2(p, dst)
            copied.append(dst)
        return copied

    return out_paths
