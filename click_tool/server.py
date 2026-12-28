#!/usr/bin/env python3

#Note:
#The sections relating to the align tool were initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.
#All UI apsects were developed by the author, as well as the sections pertaining to the Review tool.

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Body, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ----------------------------
# Config
# ----------------------------

def _repo_root() -> Path:
    # click_tool/server.py -> repo root is one folder up from click_tool/
    return Path(__file__).resolve().parents[1]

def _load_cfg(repo: Path) -> Dict[str, Any]:
    defaults = repo / "config" / "defaults.json"
    local = repo / "config" / "local.json"

    if not defaults.exists():
        raise RuntimeError(f"Missing config/defaults.json at: {defaults}")

    cfg: Dict[str, Any] = json.loads(defaults.read_text(encoding="utf-8"))
    if local.exists():
        local_cfg = json.loads(local.read_text(encoding="utf-8"))
        for k, v in local_cfg.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg

def _resolve_path(repo: Path, p: str, fallback: str) -> Path:
    raw = (p or fallback).strip()
    pp = Path(raw).expanduser()
    if not pp.is_absolute():
        pp = (repo / pp).resolve()
    else:
        pp = pp.resolve()
    return pp


REPO = _repo_root()
CFG = _load_cfg(REPO)

_env_runs = os.getenv("RUNS_ROOT", "").strip()
if _env_runs:
    PIPELINE_RUNS_ROOT = Path(_env_runs).expanduser().resolve()
else:
    PIPELINE_RUNS_ROOT = _resolve_path(
        REPO,
        str(CFG.get("paths", {}).get("runs_root", "Runs")),
        "Runs",
    )

PIPELINE_RUNS_ROOT.mkdir(parents=True, exist_ok=True)

BASE_RUNS = _resolve_path(
    REPO,
    str(CFG.get("review_ui", {}).get("ui_sessions_root", "")),
    str(PIPELINE_RUNS_ROOT / "ui_sessions"),
)
BASE_RUNS.mkdir(parents=True, exist_ok=True)

PIPE_MOUNTS = BASE_RUNS / "_pipeline_mounts"
PIPE_MOUNTS.mkdir(parents=True, exist_ok=True)

PYTHON_EXE = os.environ.get("CLICK_TOOL_PYTHON", "")
if not PYTHON_EXE:
    PYTHON_EXE = shutil.which("python") or "python"

CLICK_SCRIPT = _resolve_path(
    REPO,
    str(CFG.get("review_ui", {}).get("click_script", "")),
    "object_removal/segmentation_scripts/click_mask_and_label.py",
)

# Align tool path
ALIGN_DIR = Path(__file__).parent / "align_tool"

# ----------------------------
# FastAPI
# ----------------------------
app = FastAPI(title="Click Remove Tool")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve run artifacts
app.mount("/runs", StaticFiles(directory=str(BASE_RUNS), html=False, follow_symlink=True), name="runs")
app.mount("/pipe", StaticFiles(directory=str(PIPE_MOUNTS), html=False, follow_symlink=True), name="pipe")

# Serve align tool static files
if ALIGN_DIR.exists():
    app.mount("/align_static", StaticFiles(directory=str(ALIGN_DIR), html=False), name="align_static")
else:
    print(f"[WARN] ALIGN_DIR does not exist: {ALIGN_DIR}")

# ----------------------------
# Models
# ----------------------------
class ClickRequest(BaseModel):
    run_id: str
    u: int
    v: int
    pos: List[List[int]] = []
    neg: List[List[int]] = []
    topk: int = 5
    candidates: int = 3
    close_k: int = 3
    close_iters: int = 1
    model_type: str = "vit_h"
    sam_checkpoint: str = ""
    device: str = "auto"

class SelectRequest(BaseModel):
    run_id: str
    candidate_index: int
    label: str
    category: str

class AttachPipelineRequest(BaseModel):
    run_root: str
    step: int

class PipelineSelectRequest(BaseModel):
    pipe_id: str
    candidate_index: int  # -2 => done, -1 => confirm proposed, >=0 => candidate
    label: str
    category: str

class SaveEditedMaskRequest(BaseModel):
    mode: str  # "session" | "pipeline"
    run_id: Optional[str] = None
    pipe_id: Optional[str] = None
    data_url: str

class AlignAttachRequest(BaseModel):
    run_root: str

# ----------------------------
# Helpers
# ----------------------------
def _safe_run_id() -> str:
    return uuid.uuid4().hex[:12]

def _session_dir(run_id: str) -> Path:
    d = BASE_RUNS / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d

def _write_json(p: Path, data: Dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")

def _read_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))

def _session_state_path(run_id: str) -> Path:
    return _session_dir(run_id) / "state.json"

def _load_state(run_id: str) -> Dict[str, Any]:
    p = _session_state_path(run_id)
    if p.exists():
        return _read_json(p)
    return {}

def _save_state(run_id: str, st: Dict[str, Any]) -> None:
    _write_json(_session_state_path(run_id), st)

def _copy_or_save_uploaded_image(run_id: str, image_path: Optional[str], upload: Optional[UploadFile]) -> Path:
    d = _session_dir(run_id)
    out_img = d / "image.png"

    if upload is not None:
        data = upload.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty upload")
        out_img.write_bytes(data)
        return out_img

    if not image_path:
        raise HTTPException(status_code=400, detail="Provide image_path or upload a file")

    p = Path(image_path).expanduser()
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=400, detail=f"image_path not found: {p}")

    shutil.copy(p, out_img)
    return out_img

def _ensure_click_script_exists():
    if not CLICK_SCRIPT.exists():
        raise HTTPException(status_code=500, detail=f"click_mask_and_label.py not found at: {CLICK_SCRIPT}")

def _normalise_run_root(run_root_str: str) -> Path:
    rr = Path(run_root_str).expanduser().resolve()
    try:
        rr.relative_to(PIPELINE_RUNS_ROOT.resolve())
    except Exception:
        raise HTTPException(status_code=400, detail=f"run_root must be inside {PIPELINE_RUNS_ROOT}. Got: {rr}")
    if not rr.exists():
        raise HTTPException(status_code=400, detail=f"run_root does not exist: {rr}")
    return rr

def _review_request_path(run_root: Path, step: int) -> Path:
    return run_root / "review" / f"s{step:02d}" / "review_request.json"

def _ensure_pipeline_mount(pipe_id: str, run_root: Path) -> Path:
    mount_path = PIPE_MOUNTS / pipe_id
    if mount_path.exists():
        return mount_path

    if os.name == "nt":
        cmd = ["cmd", "/c", "mklink", "/J", str(mount_path), str(run_root)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise HTTPException(status_code=500, detail=f"Failed to create junction: {e.stdout}\n{e.stderr}")
    else:
        try:
            os.symlink(str(run_root), str(mount_path), target_is_directory=True)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to create symlink: {repr(e)}")

    return mount_path

def _pipeline_state_path(pipe_id: str) -> Path:
    return PIPE_MOUNTS / pipe_id / "_ui_pipeline_state.json"

def _save_pipeline_state(pipe_id: str, state: Dict[str, Any]) -> None:
    _write_json(_pipeline_state_path(pipe_id), state)

def _load_pipeline_state(pipe_id: str) -> Dict[str, Any]:
    p = _pipeline_state_path(pipe_id)
    if not p.exists():
        return {}
    return _read_json(p)

def _parse_points_json(s: str) -> List[List[int]]:
    try:
        pts = json.loads(s)
        if not isinstance(pts, list):
            return []
        out: List[List[int]] = []
        for item in pts:
            if not (isinstance(item, list) or isinstance(item, tuple)) or len(item) != 2:
                continue
            out.append([int(item[0]), int(item[1])])
        return out
    except Exception:
        return []

# ----------------------------
# API
# ----------------------------
@app.get("/health")
def health():
    return {
        "ok": True,
        "python": PYTHON_EXE,
        "base_runs": str(BASE_RUNS),
        "pipeline_root": str(PIPELINE_RUNS_ROOT),
        "pipe_mounts": str(PIPE_MOUNTS),
    }

# ---------- ALIGN TOOL ----------
@app.post("/api/align/attach_pipeline")
def align_attach_pipeline(req: AlignAttachRequest):
    """
    Creates a /pipe/{pipe_id} mount pointing at pipeline run_root.
    Returns URLs for the align tool to autoload.
    """
    run_root = _normalise_run_root(req.run_root)

    # Create new mount
    pipe_id = _safe_run_id()
    _ensure_pipeline_mount(pipe_id, run_root)

    align_dir = run_root / "align"
    if not align_dir.exists():
        raise HTTPException(status_code=404, detail=f"align folder not found in run_root: {align_dir}")

    needed = ["photo.png", "depth.f32", "K.json", "room_collider.glb"]
    missing = [n for n in needed if not (align_dir / n).exists()]
    if missing:
        raise HTTPException(status_code=404, detail=f"Missing align files in {align_dir}: {missing}")

    depth_meta_path = align_dir / "depth_meta.json"
    if not depth_meta_path.exists():
        alt = align_dir / "depth.json"
        if alt.exists():
            depth_meta_path = alt
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Missing depth metadata (expected depth_meta.json or depth.json) in {align_dir}"
            )

    # Save pipeline state (so save_transform can resolve run_root later)
    state = {
        "mode": "align",
        "pipe_id": pipe_id,
        "run_root": str(run_root),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    _save_pipeline_state(pipe_id, state)

    base = f"/pipe/{pipe_id}/align"
    return {
        "pipe_id": pipe_id,
        "run_root": str(run_root),
        "photo_url": f"{base}/photo.png",
        "depth_f32_url": f"{base}/depth.f32",
        "depth_meta_url": f"{base}/{depth_meta_path.name}",
        "k_url": f"{base}/K.json",
        "glb_url": f"{base}/room_collider.glb",
        "save_transform_url": "/api/align/transform",
    }

@app.post("/api/align/transform")
def align_save_transform(
    payload: Dict[str, Any] = Body(...),
    pipe_id: Optional[str] = None,
):
    """
    Saves transform payload into:
      <run_root>/align/transform.json

    Accepts either:
      A) { "run_root": "...", "transform": {...} }
      B) (legacy) POST /api/align/transform?pipe_id=XYZ with body = transform object
         -> run_root is recovered from _ui_pipeline_state.json
    """
    try:
        # ----------------------------
        # Figure out run_root
        # ----------------------------
        run_root_str = (payload.get("run_root") or "").strip()

        # Legacy support: pipe_id query parameter
        if not run_root_str and pipe_id:
            st = _load_pipeline_state(pipe_id)
            if st and st.get("run_root"):
                run_root_str = str(st["run_root"]).strip()

        if not run_root_str:
            raise HTTPException(
                status_code=400,
                detail="Missing run_root. Send {run_root, transform} or pass ?pipe_id=... (legacy).",
            )

        run_root = _normalise_run_root(run_root_str)

        # ----------------------------
        # Figure out transform object
        # ----------------------------
        if "transform" in payload and isinstance(payload["transform"], dict):
            transform_obj = payload["transform"]
        else:
            transform_obj = payload

        if not isinstance(transform_obj, dict):
            raise HTTPException(status_code=400, detail="transform must be an object/dict.")

        align_dir = run_root / "align"
        align_dir.mkdir(parents=True, exist_ok=True)

        outp = align_dir / "transform.json"
        _write_json(outp, transform_obj)

        return {"ok": True, "transform_path": str(outp)}

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": repr(e)})

@app.get("/api/align/transform_download")
def align_download_transform(pipe_id: str = Query(..., description="pipe_id from attach_pipeline")):
    st = _load_pipeline_state(pipe_id)
    if not st or not st.get("run_root"):
        raise HTTPException(status_code=404, detail=f"Unknown pipe_id: {pipe_id}")

    run_root = _normalise_run_root(str(st["run_root"]))
    path = run_root / "align" / "transform.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"transform.json not found at: {path}")

    return FileResponse(
        str(path),
        media_type="application/json",
        filename="transform.json",
    )

# ---------- Session mode ----------
@app.post("/start")
async def start(
    image_path: str = Form("", description="Server-side path to image"),
    upload: UploadFile | None = File(default=None),
):
    run_id = _safe_run_id()
    img = _copy_or_save_uploaded_image(run_id, image_path if image_path.strip() else None, upload)

    st = {
        "run_id": run_id,
        "mode": "session",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image": str(img),
        "image_url": f"/runs/{run_id}/image.png",
        "last_click": None,
        "last_result": None,
        "selected": None,
    }
    _save_state(run_id, st)
    return st

@app.post("/click")
def click(req: ClickRequest):
    _ensure_click_script_exists()
    st = _load_state(req.run_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {req.run_id}")

    sess = _session_dir(req.run_id)
    img_path = sess / "image.png"
    if not img_path.exists():
        raise HTTPException(status_code=500, detail="Session image missing")

    click_out = sess / "click"
    click_out.mkdir(parents=True, exist_ok=True)

    sam_ckpt = req.sam_checkpoint or st.get("sam_checkpoint", "")
    if not sam_ckpt:
        raise HTTPException(status_code=400, detail="sam_checkpoint is required")

    cmd = [
        PYTHON_EXE, str(CLICK_SCRIPT),
        "--image", str(img_path),
        "--sam-checkpoint", str(sam_ckpt),
        "--model-type", req.model_type,
        "--u", str(req.u),
        "--v", str(req.v),
        "--out-dir", str(click_out),
        "--topk", str(req.topk),
        "--candidates", str(req.candidates),
        "--close-k", str(req.close_k),
        "--close-iters", str(req.close_iters),
        "--device", req.device,
    ]

    for pu, pv in req.pos:
        cmd += ["--pos", str(int(pu)), str(int(pv))]
    for nu, nv in req.neg:
        cmd += ["--neg", str(int(nu)), str(int(nv))]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"click script failed: {repr(e)}")

    out_json = click_out / "click_result.json"
    if not out_json.exists():
        raise HTTPException(status_code=500, detail="click_result.json not produced")

    result = _read_json(out_json)

    for c in result.get("candidates", []):
        mp = Path(c["mask_path"])
        try:
            rel = mp.relative_to(BASE_RUNS)
            c["mask_url"] = f"/runs/{rel.as_posix()}"
        except Exception:
            c["mask_url"] = f"/runs/{req.run_id}/click/masks/{mp.name}"

    st["last_click"] = {"u": req.u, "v": req.v, "pos": req.pos, "neg": req.neg}
    st["last_result"] = {"result_json": str(out_json), "result_url": f"/runs/{req.run_id}/click/click_result.json"}
    st["sam_checkpoint"] = sam_ckpt
    _save_state(req.run_id, st)

    return result

@app.post("/select")
def select(req: SelectRequest):
    st = _load_state(req.run_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {req.run_id}")

    sess = _session_dir(req.run_id)
    out_json = sess / "click" / "click_result.json"
    if not out_json.exists():
        raise HTTPException(status_code=400, detail="No click_result.json yet. Click first.")

    result = _read_json(out_json)
    cands = result.get("candidates", [])
    if req.candidate_index < 0 or req.candidate_index >= len(cands):
        raise HTTPException(status_code=400, detail=f"candidate_index out of range: {req.candidate_index}")

    chosen = cands[req.candidate_index]
    mask_path = Path(chosen["mask_path"])
    if not mask_path.exists():
        raise HTTPException(status_code=500, detail=f"Mask file missing: {mask_path}")

    sel_dir = sess / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)
    selected_mask = sel_dir / "selected_mask.png"
    shutil.copy(mask_path, selected_mask)

    decision = {
        "run_id": req.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image": st.get("image"),
        "click": st.get("last_click"),
        "chosen_candidate": req.candidate_index,
        "chosen_mask": str(selected_mask),
        "label": req.label,
        "category": req.category,
        "source": "manual_ui",
    }
    decision_path = sel_dir / "manual_selection.json"
    _write_json(decision_path, decision)

    st["selected"] = {
        "selected_mask": str(selected_mask),
        "selected_mask_url": f"/runs/{req.run_id}/selection/selected_mask.png",
        "decision_json": str(decision_path),
        "decision_url": f"/runs/{req.run_id}/selection/manual_selection.json",
    }
    _save_state(req.run_id, st)
    return st["selected"]

# ---------- Pipeline mode ----------
@app.post("/attach_pipeline")
def attach_pipeline(req: AttachPipelineRequest):
    run_root = _normalise_run_root(req.run_root)
    rr_json = _review_request_path(run_root, req.step)
    if not rr_json.exists():
        raise HTTPException(status_code=404, detail=f"review_request.json not found: {rr_json}")

    review_req = _read_json(rr_json)
    pipe_id = _safe_run_id()
    _ensure_pipeline_mount(pipe_id, run_root)

    def rel_url(p: str) -> str:
        pp = Path(p).resolve()
        rel = pp.relative_to(run_root.resolve())
        return f"/pipe/{pipe_id}/{rel.as_posix()}"

    review_req["image_url"] = rel_url(review_req["image"])

    proposed = (review_req.get("proposed_mask") or "").strip()
    review_req["proposed_mask_url"] = rel_url(proposed) if proposed else ""

    preview = (review_req.get("preview_overlay") or "").strip()
    review_req["preview_overlay_url"] = rel_url(preview) if preview else ""

    state = {
        "mode": "pipeline",
        "pipe_id": pipe_id,
        "run_root": str(run_root),
        "step": int(req.step),
        "review_request_path": str(rr_json),
        "review_request": review_req,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    _save_pipeline_state(pipe_id, state)
    return {"mode": "pipeline", "pipe_id": pipe_id, "run_root": str(run_root), "step": int(req.step), "review": review_req}

@app.post("/pipeline_click")
def pipeline_click(
    pipe_id: str = Form(...),
    u: int = Form(...),
    v: int = Form(...),
    pos: str = Form("[]"),
    neg: str = Form("[]"),
    topk: int = Form(5),
    candidates: int = Form(3),
    close_k: int = Form(3),
    close_iters: int = Form(1),
    model_type: str = Form("vit_h"),
    sam_checkpoint: str = Form(""),
    device: str = Form("auto"),
):
    _ensure_click_script_exists()

    st = _load_pipeline_state(pipe_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Unknown pipe_id: {pipe_id}")

    run_root = Path(st["run_root"]).resolve()
    step = int(st["step"])

    rr_json = _review_request_path(run_root, step)
    rr = _read_json(rr_json)

    img_path = Path(rr["image"]).resolve()
    if not img_path.exists():
        raise HTTPException(status_code=500, detail=f"Pipeline step image missing: {img_path}")

    manual_dir = run_root / "manual" / f"s{step:02d}"
    click_out = manual_dir / "click"
    click_out.mkdir(parents=True, exist_ok=True)

    pos_pts = _parse_points_json(pos)
    neg_pts = _parse_points_json(neg)

    ckpt = sam_checkpoint.strip()
    if not ckpt:
        cfg = run_root / "config_used.json"
        if cfg.exists():
            try:
                cfgj = _read_json(cfg)
                ckpt = str(cfgj.get("sam_checkpoint", "")).strip()
            except Exception:
                ckpt = ""
    if not ckpt:
        raise HTTPException(status_code=400, detail="sam_checkpoint is required")

    cmd = [
        PYTHON_EXE, str(CLICK_SCRIPT),
        "--image", str(img_path),
        "--sam-checkpoint", str(ckpt),
        "--model-type", model_type,
        "--u", str(int(u)),
        "--v", str(int(v)),
        "--out-dir", str(click_out),
        "--topk", str(int(topk)),
        "--candidates", str(int(candidates)),
        "--close-k", str(int(close_k)),
        "--close-iters", str(int(close_iters)),
        "--device", device,
    ]

    for pu, pv in pos_pts:
        cmd += ["--pos", str(int(pu)), str(int(pv))]
    for nu, nv in neg_pts:
        cmd += ["--neg", str(int(nu)), str(int(nv))]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"click script failed: {repr(e)}")

    out_json = click_out / "click_result.json"
    if not out_json.exists():
        raise HTTPException(status_code=500, detail="click_result.json not produced")

    result = _read_json(out_json)

    def rel_url(pp: Path) -> str:
        rel = pp.resolve().relative_to(run_root.resolve())
        return f"/pipe/{pipe_id}/{rel.as_posix()}"

    for c in result.get("candidates", []):
        mp = Path(c["mask_path"]).resolve()
        c["mask_url"] = rel_url(mp) if mp.exists() else ""

    st["last_click"] = {"u": int(u), "v": int(v), "pos": pos_pts, "neg": neg_pts}
    st["last_click_result"] = str(out_json)
    _save_pipeline_state(pipe_id, st)

    return result

@app.post("/pipeline_select")
def pipeline_select(req: PipelineSelectRequest):
    st = _load_pipeline_state(req.pipe_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Unknown pipe_id: {req.pipe_id}")

    run_root = Path(st["run_root"]).resolve()
    step = int(st["step"])

    rr_json = _review_request_path(run_root, step)
    rr = _read_json(rr_json)

    manual_dir = run_root / "manual" / f"s{step:02d}"
    manual_dir.mkdir(parents=True, exist_ok=True)

    def rel_url(pp: Path) -> str:
        rel = pp.resolve().relative_to(run_root.resolve())
        return f"/pipe/{req.pipe_id}/{rel.as_posix()}"

    if req.candidate_index == -2:
        done_path = manual_dir / "USER_DONE.json"
        payload = {
            "mode": "pipeline",
            "pipe_id": req.pipe_id,
            "run_root": str(run_root),
            "step": step,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "action": "done",
            "label": req.label,
            "category": req.category,
        }
        _write_json(done_path, payload)
        return {
            "action": "done",
            "done_json": str(done_path),
            "done_url": rel_url(done_path),
            "manual_dir": str(manual_dir),
            "next": "Pipeline will stop cleanly.",
        }

    selected_mask = manual_dir / "selected_mask.png"

    if req.candidate_index == -1:
        proposed = (rr.get("proposed_mask") or "").strip()
        if not proposed:
            raise HTTPException(status_code=400, detail="No proposed mask exists for this step. Click-select a mask instead.")
        proposed_p = Path(proposed).resolve()
        if not proposed_p.exists():
            raise HTTPException(status_code=500, detail=f"proposed_mask missing: {proposed_p}")
        shutil.copy(proposed_p, selected_mask)
        chosen_src = str(proposed_p)
        chosen_idx = -1
        click_info = None
    else:
        out_json = manual_dir / "click" / "click_result.json"
        if not out_json.exists():
            raise HTTPException(status_code=400, detail="No click_result.json for this step. Click first or choose Done.")
        result = _read_json(out_json)
        cands = result.get("candidates", [])
        if req.candidate_index < 0 or req.candidate_index >= len(cands):
            raise HTTPException(status_code=400, detail=f"candidate_index out of range: {req.candidate_index}")
        chosen = cands[req.candidate_index]
        mask_path = Path(chosen["mask_path"]).resolve()
        if not mask_path.exists():
            raise HTTPException(status_code=500, detail=f"Mask file missing: {mask_path}")
        shutil.copy(mask_path, selected_mask)
        chosen_src = str(mask_path)
        chosen_idx = int(req.candidate_index)
        click_info = st.get("last_click")

    decision = {
        "mode": "pipeline",
        "pipe_id": req.pipe_id,
        "run_root": str(run_root),
        "step": step,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image": rr.get("image"),
        "proposed_mask": rr.get("proposed_mask"),
        "chosen_candidate": chosen_idx,
        "chosen_mask_src": chosen_src,
        "chosen_mask": str(selected_mask),
        "click": click_info,
        "label": req.label,
        "category": req.category,
        "source": "manual_ui",
    }
    decision_path = manual_dir / "manual_selection.json"
    _write_json(decision_path, decision)

    return {
        "selected_mask": str(selected_mask),
        "selected_mask_url": rel_url(selected_mask),
        "decision_json": str(decision_path),
        "decision_url": rel_url(decision_path),
        "manual_dir": str(manual_dir),
        "next": "Pipeline will continue automatically.",
    }

@app.post("/save_edited_mask")
def save_edited_mask(req: SaveEditedMaskRequest):
    if not req.data_url.startswith("data:image/png;base64,"):
        raise HTTPException(status_code=400, detail="Expected data:image/png;base64,...")

    raw = base64.b64decode(req.data_url.split(",", 1)[1])

    if req.mode == "session":
        if not req.run_id:
            raise HTTPException(status_code=400, detail="run_id required for session mode")
        sess = _session_dir(req.run_id)
        sel_dir = sess / "selection"
        sel_dir.mkdir(parents=True, exist_ok=True)
        outp = sel_dir / "selected_mask.png"
        outp.write_bytes(raw)
        return {
            "ok": True,
            "selected_mask": str(outp),
            "selected_mask_url": f"/runs/{req.run_id}/selection/selected_mask.png",
        }

    if req.mode == "pipeline":
        if not req.pipe_id:
            raise HTTPException(status_code=400, detail="pipe_id required for pipeline mode")
        st = _load_pipeline_state(req.pipe_id)
        if not st:
            raise HTTPException(status_code=404, detail=f"Unknown pipe_id: {req.pipe_id}")
        run_root = Path(st["run_root"]).resolve()
        step = int(st["step"])
        manual_dir = run_root / "manual" / f"s{step:02d}"
        manual_dir.mkdir(parents=True, exist_ok=True)
        outp = manual_dir / "selected_mask.png"
        outp.write_bytes(raw)
        return {"ok": True, "selected_mask": str(outp)}

    raise HTTPException(status_code=400, detail="mode must be 'session' or 'pipeline'")

# ----------------------------
# UI routes
# ----------------------------
@app.get("/")
def root():
    here = Path(__file__).parent
    index = here / "index.html"
    if not index.exists():
        raise HTTPException(status_code=500, detail=f"index.html missing next to server.py: {index}")
    return FileResponse(str(index))

@app.get("/app.js")
def app_js():
    here = Path(__file__).parent
    p = here / "app.js"
    if not p.exists():
        raise HTTPException(status_code=500, detail=f"app.js missing next to server.py: {p}")
    return FileResponse(str(p), media_type="text/javascript")

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)

@app.get("/align")
def align_root():
    index = ALIGN_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=500, detail=f"align_tool/index.html missing: {index}")
    return FileResponse(str(index))

@app.get("/align/app.js")
def align_app_js():
    p = ALIGN_DIR / "app.js"
    if not p.exists():
        raise HTTPException(status_code=500, detail=f"align_tool/app.js missing: {p}")
    return FileResponse(str(p), media_type="text/javascript")

@app.get("/align/vendor/{path:path}")
def align_vendor(path: str):
    p = ALIGN_DIR / "vendor" / path
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Missing vendor file: {p}")
    # Let StaticFiles handle this if you prefer, but this works too
    return FileResponse(str(p))