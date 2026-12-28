#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict


def load_config(repo_root: Path | None = None) -> Dict[str, Any]:
    """
    Load config/defaults.json, then overlay config/local.json if present.
    Environment variables can override a few key paths too.

    Returns a dict suitable to pass as pipeline_cfg.
    """
    if repo_root is None:
        # tools/ -> repo root
        repo_root = Path(__file__).resolve().parents[1]

    defaults_path = repo_root / "config" / "defaults.json"
    local_path = repo_root / "config" / "local.json"

    if not defaults_path.exists():
        raise FileNotFoundError(f"Missing defaults config: {defaults_path}")

    cfg: Dict[str, Any] = json.loads(defaults_path.read_text(encoding="utf-8"))

    if local_path.exists():
        local_cfg: Dict[str, Any] = json.loads(local_path.read_text(encoding="utf-8"))
        cfg = deep_merge(cfg, local_cfg)

    # Optional env overrides
    sam_ckpt = os.getenv("SAM_CHECKPOINT")
    if sam_ckpt:
        cfg.setdefault("sam", {})
        cfg["sam"]["checkpoint"] = sam_ckpt

    runs_root = os.getenv("RUNS_ROOT")
    if runs_root:
        cfg.setdefault("paths", {})
        cfg["paths"]["runs_root"] = runs_root

    models_root = os.getenv("MODELS_ROOT")
    if models_root:
        cfg.setdefault("paths", {})
        cfg["paths"]["models_root"] = models_root

    return cfg


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out
