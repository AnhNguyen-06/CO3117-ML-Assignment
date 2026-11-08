"""E7 result logging, reproducibility checks and validation-only ablations."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from modules.grid_expansion import config_hash
from modules.results_store import append_row, git_commit
from modules.tabnet_data import TabnetDataBundle
from modules.tabnet_pipeline import (
    DEFAULT_TABNET_CONFIG,
    make_tabnet,
    train_tabnet,
)

E7_RESULTS = Path("reports/results/E7.csv")

# Each row changes one factor relative to DEFAULT_TABNET_CONFIG.
E7_ABLATIONS = (
    {"n_d": 8, "n_a": 8},
    {"n_d": 32, "n_a": 32},
    {"n_steps": 3},
    {"n_steps": 5},
    {"cat_emb_dim_override": 1},
    {"weights": 0},
)


def record_e7(
    config: dict,
    info: dict,
    n_rows: int,
    *,
    results_path: str | Path = E7_RESULTS,
    run_by: str = "Bao",
) -> dict:
    """Append a validation result using the shared experiment CSV schema."""
    row = {
        "batch": "E7",
        "config_hash": config_hash(config),
        "config": json.dumps(config, sort_keys=True),
        "model": "tabnet",
        "git_commit": git_commit(),
        "run_by": run_by,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(n_rows),
        "n_folds": 1,
        "fit_time_s": round(float(info["fit_time_s"]), 3),
        "notes": (
            f"validation; weights={config['weights']}; epochs={info['epochs_run']}; "
            f"best_valid_auc={info['best_valid_auc']:.5f}; epoch_seconds="
            + json.dumps([round(float(value), 3) for value in info["epoch_seconds"]])
        ),
    }
    for metric, value in info["metrics"].items():
        row[f"{metric}_mean"] = round(float(value), 5)
        row[f"{metric}_std"] = 0.0

    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    append_row(path, row)
    return row


def run_e7_experiment(
    bundle: TabnetDataBundle,
    overrides: dict | None = None,
    *,
    results_path: str | Path = E7_RESULTS,
    run_by: str = "Bao",
):
    """Train one E7 configuration, append its row and return model, info and config."""
    config = {**DEFAULT_TABNET_CONFIG, **(overrides or {})}
    model, info = train_tabnet(bundle, config, weights=config["weights"])
    record_e7(
        config,
        info,
        n_rows=len(bundle.y_train) + len(bundle.y_val),
        results_path=results_path,
        run_by=run_by,
    )
    return model, info, config


def verify_tabnet_reproducibility(
    bundle: TabnetDataBundle,
    config: dict | None = None,
    *,
    atol: float = 1e-6,
) -> dict:
    """Compare same-seed validation probabilities before/after save-load and retraining."""
    config = {**DEFAULT_TABNET_CONFIG, **(config or {})}
    model_a, info_a = train_tabnet(bundle, config, weights=config["weights"])
    prob_a = model_a.predict_proba(bundle.X_val)[:, 1]

    with tempfile.TemporaryDirectory() as temp_dir:
        saved_path = model_a.save_model(str(Path(temp_dir) / "tabnet_e7"))
        restored = make_tabnet(bundle, config)
        restored.load_model(saved_path)
        prob_restored = restored.predict_proba(bundle.X_val)[:, 1]

    model_b, _ = train_tabnet(bundle, config, weights=config["weights"])
    prob_b = model_b.predict_proba(bundle.X_val)[:, 1]

    save_load_diff = float(np.max(np.abs(prob_a - prob_restored)))
    repeat_diff = float(np.max(np.abs(prob_a - prob_b)))
    if save_load_diff > atol:
        raise AssertionError(f"Save/load probabilities differ by {save_load_diff}.")
    if repeat_diff > atol:
        raise AssertionError(f"Same-seed probabilities differ by {repeat_diff}.")
    return {
        "save_load_max_abs_diff": save_load_diff,
        "same_seed_max_abs_diff": repeat_diff,
        "epochs_run": info_a["epochs_run"],
    }


def run_e7_ablation(
    bundle: TabnetDataBundle,
    *,
    results_path: str | Path = E7_RESULTS,
    run_by: str = "Bao",
) -> list[dict]:
    """Run six one-factor configurations using only the training/validation split."""
    rows = []
    for changes in E7_ABLATIONS:
        _, info, config = run_e7_experiment(
            bundle,
            changes,
            results_path=results_path,
            run_by=run_by,
        )
        rows.append({"config": config, **info})
    return rows


__all__ = [
    "E7_ABLATIONS",
    "record_e7",
    "run_e7_ablation",
    "run_e7_experiment",
    "verify_tabnet_reproducibility",
]
