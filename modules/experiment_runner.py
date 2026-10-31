"""Expand a batch from configs/kick.yaml, cross-validate each config, append one CSV row per config.

    cfg = load_config("configs/kick.yaml")
    run_batch("E3", cfg, X_train, y_train, run_by="Tuấn Anh")   # -> reports/results/E3.csv
    load_results("E3")

Pass the training rows only (holdout_split); the test set is touched once, in E6. Batches E5-<model> and
E5final-<model> write one file per model so that four branches never append to the same CSV.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from modules.data_download import dataset_spec
from modules.pipeline_slots import assemble, collect_models, model_entry

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "reports" / "results"
METRICS = ("f1_macro", "accuracy", "precision_kick", "recall_kick", "f1_kick", "roc_auc", "avg_precision")
COLUMNS = (["batch", "config_hash", "config", "model", "git_commit", "run_by", "run_at", "n_rows", "n_folds",
            "fit_time_s"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")] + ["notes"])
E5FINAL_TOP = 3
SCORERS = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "precision_kick": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall_kick": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1_kick": make_scorer(f1_score, pos_label=1, zero_division=0),
    # threshold-free scores use decision_function when the model has one, else predict_proba[:, 1]
    "roc_auc": "roc_auc",
    "avg_precision": "average_precision",
}


def build_pipeline(run_cfg: dict):
    """The sklearn Pipeline for one expanded config (see modules/pipeline_slots.py)."""
    return assemble(run_cfg)[0]


def cv_evaluate(pipe, X, y, cv_cfg: dict, fit_params: dict | None = None) -> dict:
    """Stratified k-fold CV on the training rows: mean and std (over folds) of the seven metrics, mean fit time."""
    cv = StratifiedKFold(n_splits=cv_cfg.get("n_splits", 5), shuffle=True, random_state=cv_cfg.get("seed", 42))
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORERS, params=fit_params or None,
                         n_jobs=cv_cfg.get("n_jobs", 1), error_score="raise")
    out = {"n_folds": cv.get_n_splits(), "fit_time_s": round(float(np.mean(res["fit_time"])), 3)}
    for m in METRICS:
        out[f"{m}_mean"] = round(float(np.mean(res[f"test_{m}"])), 5)
        out[f"{m}_std"] = round(float(np.std(res[f"test_{m}"])), 5)
    return out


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


def expand_grid(batch: str, cfg: dict, results_dir: Path | str = RESULTS_DIR) -> list[dict]:
    """Every config of a batch: `defaults` plus exactly the keys that batch changes, without duplicates."""
    defaults = dict(cfg["defaults"])
    allowed = set(defaults)
    if batch.startswith("E5-"):
        model = batch[3:]
        if model not in cfg["models"]:
            raise KeyError(f"No models.{model} block in the config for batch {batch}")
        combos = [_split_model_keys(model, c, allowed)
                  for c in _product(cfg["models"][model], set(cfg["models"][model]))]
    elif batch.startswith("E5final-"):
        model = batch[len("E5final-"):]
        top = load_results(f"E5-{model}", results_dir).nlargest(E5FINAL_TOP, "f1_macro_mean")
        keep = set(cfg["models"].get(model, {})) & allowed  # pipeline keys the E5 grid set, e.g. subsample
        combos = [{"model": model, "model_params": c["model_params"], **{k: c[k] for k in keep}}
                  for c in map(json.loads, top["config"])]
    else:
        if batch not in cfg["grid"]:
            raise KeyError(f"No grid.{batch} block in the config")
        spec = cfg["grid"][batch]
        combos = [c for part in (spec if isinstance(spec, list) else [spec]) for c in _product(part, allowed)]
    configs, seen = [], set()
    for combo in combos:
        run_cfg = {**defaults, **combo, "high_cardinality_cols": list(cfg["high_cardinality_cols"])}
        h = config_hash(run_cfg)
        if h not in seen:
            seen.add(h)
            configs.append(run_cfg)
    return configs


def git_commit() -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10)
    try:
        head = git("rev-parse", "--short", "HEAD")
        if head.returncode != 0:
            return "unknown"
        dirty = git("status", "--porcelain", "--", "modules", "configs").stdout.strip()
        return head.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _subsample(X, y, size, seed):
    if size is None or size >= len(y):
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=seed)
    idx = np.sort(idx)
    return X.iloc[idx], y.iloc[idx]


def run_batch(batch: str, cfg: dict, X, y, run_by: str, force: bool = False,
              results_dir: Path | str = RESULTS_DIR) -> pd.DataFrame:
    """Cross-validate every config of `batch` not yet in its CSV (all of them when force) and append the rows."""
    if len(y) == dataset_spec(cfg["dataset"])["n_rows"]:
        raise ValueError("run_batch got every row of the dataset; pass the training rows from holdout_split only")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{batch}.csv"
    done = set() if force or not path.exists() else set(pd.read_csv(path)["config_hash"])
    registry = collect_models()
    for run_cfg in expand_grid(batch, cfg, results_dir):
        h = config_hash(run_cfg)
        if h in done:
            continue
        entry = model_entry(run_cfg["model"], registry)
        Xs, ys = _subsample(X, y, run_cfg["subsample"], cfg["seed"])
        if len(ys) > entry.get("max_rows", np.inf):
            raise ValueError(f"{run_cfg['model']} is limited to {entry['max_rows']} rows, got {len(ys)}; "
                             "set subsample in the batch")
        pipe, fallbacks = assemble(run_cfg, registry)
        fit_params = entry["fit_params"](ys) if "fit_params" in entry else None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            scores = cv_evaluate(pipe, Xs, ys, cfg["cv"], fit_params)
        notes = []
        if fallbacks:
            notes.append("fallback: " + ", ".join(fallbacks))
        if len(ys) < len(y):
            notes.append(f"stratified subsample {len(ys)} of {len(y)} rows")
        n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        if n_conv:
            notes.append(f"{n_conv} ConvergenceWarning")
        row = {"batch": batch, "config_hash": h, "config": json.dumps(run_cfg, sort_keys=True), "model": run_cfg["model"],
               "git_commit": git_commit(), "run_by": run_by, "run_at": datetime.now().isoformat(timespec="seconds"),
               "n_rows": len(ys), **scores, "notes": "; ".join(notes)}
        pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"[{batch}] {run_cfg['model']} {h}: F1-macro {scores['f1_macro_mean']:.4f} "
              f"± {scores['f1_macro_std']:.4f}, fit {scores['fit_time_s']:.1f}s {row['notes']}")
    return load_results(batch, results_dir)


def load_results(batch: str | None = None, results_dir: Path | str = RESULTS_DIR, latest: bool = True) -> pd.DataFrame:
    """Read result CSVs: one batch, every E5-*.csv for "E5" (E5final-*.csv for "E5final"), or all when None.

    With latest, a config run more than once (FULL_RUN) keeps only its last row.
    """
    results_dir = Path(results_dir)
    if batch is None:
        paths = sorted(results_dir.glob("*.csv"))
    elif batch in ("E5", "E5final"):
        paths = sorted(results_dir.glob(f"{batch}-*.csv"))
    else:
        paths = [results_dir / f"{batch}.csv"]
    paths = [p for p in paths if p.exists()]
    if not paths:
        if batch is None:
            return pd.DataFrame(columns=COLUMNS)
        raise FileNotFoundError(f"No results for batch {batch} in {results_dir}")
    df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in paths], ignore_index=True)
    if latest:
        df = df.drop_duplicates(["batch", "config_hash"], keep="last").reset_index(drop=True)
    return df


def run_or_load(batch: str, cfg: dict, X, y, run_by: str, full_run: bool,
                results_dir: Path | str = RESULTS_DIR) -> pd.DataFrame:
    """The notebook's FULL_RUN switch: False reads the committed CSV (runs only configs it lacks); True reruns all."""
    return run_batch(batch, cfg, X, y, run_by, force=full_run, results_dir=results_dir)
