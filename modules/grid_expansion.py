"""Turn a batch of configs/kick.yaml into the list of run configs: `defaults` plus the keys that batch changes.

grid.<batch>: a mapping is a full grid, a list of mappings a union of small grids. Batch E5-<model> expands
models.<model>; E5final-<model> takes the top E5FINAL_TOP rows of E5-<model>.csv by F1-macro.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

from modules.results_store import RESULTS_DIR, load_results

E5FINAL_TOP = 3


def config_hash(run_cfg: dict) -> str:
    return hashlib.sha1(json.dumps(run_cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _product(grid: dict, allowed: set) -> list[dict]:
    unknown = set(grid) - allowed
    if unknown:
        raise ValueError(f"Unknown config keys {sorted(unknown)}; known: {sorted(allowed)}")
    bad = [k for k, v in grid.items() if not isinstance(v, list)]
    if bad:
        raise ValueError(f"Grid values must be lists of choices; fix {bad} (a single choice is [value])")
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def _split_model_keys(model: str, combo: dict, pipeline_keys: set) -> dict:
    """In a models.<model> block, keys of `defaults` (e.g. subsample) set the pipeline; the rest are hyperparameters."""
    run = {"model": model, "model_params": {k: v for k, v in combo.items() if k not in pipeline_keys}}
    run.update({k: v for k, v in combo.items() if k in pipeline_keys})
    return run


def _batch_combos(batch: str, cfg: dict, allowed: set, results_dir: Path | str) -> list[dict]:
    if batch.startswith("E5-"):
        model = batch[3:]
        if model not in cfg["models"]:
            raise KeyError(f"No models.{model} block in the config for batch {batch}")
        return [_split_model_keys(model, c, allowed) for c in _product(cfg["models"][model], set(cfg["models"][model]))]
    if batch.startswith("E5final-"):
        model = batch[len("E5final-"):]
        top = load_results(f"E5-{model}", results_dir).nlargest(E5FINAL_TOP, "f1_macro_mean")
        keep = set(cfg["models"].get(model, {})) & allowed  # pipeline keys the E5 grid set, e.g. subsample
        return [{"model": model, "model_params": c["model_params"], **{k: c[k] for k in keep}}
                for c in map(json.loads, top["config"])]
    if batch not in cfg["grid"]:
        raise KeyError(f"No grid.{batch} block in the config")
    spec = cfg["grid"][batch]
    return [c for part in (spec if isinstance(spec, list) else [spec]) for c in _product(part, allowed)]


def expand_grid(batch: str, cfg: dict, results_dir: Path | str = RESULTS_DIR) -> list[dict]:
    """Every config of a batch: `defaults` plus exactly the keys that batch changes, without duplicates."""
    defaults = dict(cfg["defaults"])
    configs, seen = [], set()
    for combo in _batch_combos(batch, cfg, set(defaults), results_dir):
        run_cfg = {**defaults, **combo, "high_cardinality_cols": list(cfg["high_cardinality_cols"])}
        h = config_hash(run_cfg)
        if h not in seen:
            seen.add(h)
            configs.append(run_cfg)
    return configs
