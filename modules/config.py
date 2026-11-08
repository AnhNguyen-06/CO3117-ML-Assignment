"""Read configs/kick.yaml and fix every random seed.

Every member's code reads its settings from one YAML file, so a run is described by the file plus a git commit.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

REQUIRED_KEYS = ("seed", "dataset", "split", "cv", "high_cardinality_cols", "defaults")


def load_config(path: Path | str) -> dict:
    """Read a pipeline config and check that the keys every module relies on are there."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file {path} not found; run from the repo root or pass an absolute path")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must hold a YAML mapping at the top level")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path} lacks required keys: {missing}")
    for block in ("grid", "models", "tabnet"):
        cfg[block] = cfg.get(block) or {}  # an empty block in YAML reads as None
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and, when it is installed, PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects subprocesses only; the current interpreter is already seeded
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
