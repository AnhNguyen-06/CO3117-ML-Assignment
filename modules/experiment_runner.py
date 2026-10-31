"""Expand a batch from configs/kick.yaml, cross-validate each config, append one CSV row per config.

    cfg = load_config("configs/kick.yaml")
    run_batch("E3", cfg, X_train, y_train, run_by="Tuấn Anh")   # -> reports/results/E3.csv
    load_results("E3")

Pass the training rows only (holdout_split); the test set is touched once, in E6. Batches E5-<model> and
E5final-<model> write one file per model so that four branches never append to the same CSV.
A config already in its CSV is skipped, unless force=True or its last row used a fallback for a slot whose module
is now on the branch (then it runs again and the new row supersedes the old one; see results_store.needs_run).
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from modules.data_download import dataset_spec
from modules.grid_expansion import E5FINAL_TOP, config_hash, expand_grid
from modules.pipeline_slots import assemble, collect_models, model_entry
from modules.results_store import (COLUMNS, METRICS, RESULTS_DIR, append_row, fallback_note,
                                   git_commit, load_results, needs_run, recorded_fallbacks)

__all__ = ["COLUMNS", "E5FINAL_TOP", "METRICS", "build_pipeline", "config_hash", "cv_evaluate", "expand_grid",
           "load_results", "run_batch", "run_or_load"]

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
    """Stratified k-fold CV on the training rows: mean and std (over folds) of the seven metrics, mean fit time.

    fit_params go through cross_validate(params=...), which slices per-row arrays such as model__sample_weight
    to each fold's training rows.
    """
    cv = StratifiedKFold(n_splits=cv_cfg.get("n_splits", 5), shuffle=True, random_state=cv_cfg.get("seed", 42))
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORERS, params=fit_params or None,
                         n_jobs=cv_cfg.get("n_jobs", 1), error_score="raise")
    out = {"n_folds": cv.get_n_splits(), "fit_time_s": round(float(np.mean(res["fit_time"])), 3)}
    for m in METRICS:
        out[f"{m}_mean"] = round(float(np.mean(res[f"test_{m}"])), 5)
        out[f"{m}_std"] = round(float(np.std(res[f"test_{m}"])), 5)
    return out


def _subsample(X, y, size, seed):
    if size is None or size >= len(y):
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=seed)
    idx = np.sort(idx)
    return X.iloc[idx], y.iloc[idx]


def _run_one(batch: str, run_cfg: dict, entry: dict, pipe, fallbacks: list[str], cfg: dict, X, y,
             run_by: str) -> dict:
    """Cross-validate one assembled config and return its CSV row."""
    Xs, ys = _subsample(X, y, run_cfg["subsample"], cfg["seed"])
    if len(ys) > entry.get("max_rows", np.inf):
        raise ValueError(f"{run_cfg['model']} is limited to {entry['max_rows']} rows, got {len(ys)}; "
                         "set subsample in the batch")
    fit_params = entry["fit_params"](ys) if "fit_params" in entry else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        scores = cv_evaluate(pipe, Xs, ys, cfg["cv"], fit_params)
    notes = [fallback_note(fallbacks)] if fallbacks else []
    if len(ys) < len(y):
        notes.append(f"stratified subsample {len(ys)} of {len(y)} rows")
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    if n_conv:
        notes.append(f"{n_conv} ConvergenceWarning")
    return {"batch": batch, "config_hash": config_hash(run_cfg), "config": json.dumps(run_cfg, sort_keys=True),
            "model": run_cfg["model"], "git_commit": git_commit(), "run_by": run_by,
            "run_at": datetime.now().isoformat(timespec="seconds"), "n_rows": len(ys), **scores,
            "notes": "; ".join(notes)}


def run_batch(batch: str, cfg: dict, X, y, run_by: str, force: bool = False,
              results_dir: Path | str = RESULTS_DIR):
    """Cross-validate every config of `batch` that needs a run (all of them when force) and append the rows."""
    if len(y) == dataset_spec(cfg["dataset"])["n_rows"]:
        raise ValueError("run_batch got every row of the dataset; pass the training rows from holdout_split only")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{batch}.csv"
    done = {} if force else recorded_fallbacks(path)
    registry = collect_models()
    for run_cfg in expand_grid(batch, cfg, results_dir):
        h = config_hash(run_cfg)
        pipe, fallbacks = assemble(run_cfg, registry)
        if not needs_run(h, fallbacks, done):
            continue
        if h in done:
            print(f"[{batch}] {h}: rerun, module now present for {sorted(done[h] - set(fallbacks))}")
        row = _run_one(batch, run_cfg, model_entry(run_cfg["model"], registry), pipe, fallbacks, cfg, X, y, run_by)
        append_row(path, row)
        print(f"[{batch}] {run_cfg['model']} {h}: F1-macro {row['f1_macro_mean']:.4f} "
              f"± {row['f1_macro_std']:.4f}, fit {row['fit_time_s']:.1f}s {row['notes']}")
    return load_results(batch, results_dir)


def run_or_load(batch: str, cfg: dict, X, y, run_by: str, full_run: bool,
                results_dir: Path | str = RESULTS_DIR):
    """The notebook's FULL_RUN switch: False reads the committed CSV (runs only configs that need it); True reruns all."""
    return run_batch(batch, cfg, X, y, run_by, force=full_run, results_dir=results_dir)
