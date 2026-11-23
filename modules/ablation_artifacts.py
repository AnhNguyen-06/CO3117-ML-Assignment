"""AN1.3: current-grid tables, train-only dimensions and readable ablation figures."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from modules.experiment_runner import build_pipeline, expand_grid, config_hash, load_results
from modules.plotting import apply_style, plot_ablation, save_fig


def current_results(batch, cfg, results_dir="reports/results", require_complete=True):
    """Select only the configs in this grid; historical CSV rows remain untouched."""
    expected = {config_hash(c) for c in expand_grid(batch, cfg, results_dir)}
    data = load_results(batch, results_dir)
    if batch in ("E3", "E4"):
        data, matched = _select_scaling_results(data, expected)
    else:
        data = data[data.config_hash.isin(expected)].copy()
        matched = set(data.config_hash)
    missing = expected - matched
    if require_complete and missing:
        raise ValueError(f"{batch}: {len(missing)} current configurations missing; run the batch explicitly")
    return data


def _scaling_config_hash(config, saved_hash):
    """Match the legacy no-op selector in memory, keeping the original CSV hash."""
    parsed = json.loads(config)
    if config_hash(parsed) != saved_hash:
        raise ValueError(f"Saved config does not match its hash: {saved_hash}")
    if parsed.get("feature_selection", False) is None:
        del parsed["feature_selection"]
    return config_hash(parsed)


def _select_scaling_results(data, expected):
    data = data.copy()
    data["_grid_hash"] = [_scaling_config_hash(row.config, row.config_hash) for row in data.itertuples()]
    data = data[data["_grid_hash"].isin(expected)].copy()
    data["_current"] = data["config_hash"] == data["_grid_hash"]
    # Prefer current hashes. Within the same format, overwrite with the latest saved row.
    selected = data.sort_values("_current", kind="stable").drop_duplicates("_grid_hash", keep="last")
    return selected.drop(columns=["_grid_hash", "_current"]), set(selected["_grid_hash"])


def config_label(config, batch):
    run = json.loads(config)
    if batch == "E1a":
        return run["numeric_imputer"]
    if batch == "E2":
        return run["high_cardinality_encoder"]
    if batch == "E8":
        return "+".join(run["engineered_features"]) or "none"
    if batch == "E3":
        return str(run["scaler"])
    if batch == "E4":
        return f"PCA {run['pca_variance']}"
    if batch.startswith("E5-"):
        return ", ".join(f"{k}={v}" for k, v in run["model_params"].items())
    return run["model_params"].get("strategy", run["model"])


def plot_batch(data, batch, output_dir="reports/figures"):
    """Plot each model separately, using readable configuration names and fold std."""
    apply_style()
    models = list(data.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), squeeze=False)
    for model, ax in zip(models, axes[0]):
        part = data[data.model == model].copy()
        part["label"] = [config_label(c, batch) for c in part.config]
        plot_ablation(part, batch, group_col="label", ax=ax)
        rows = ", ".join(map(str, sorted(part.n_rows.unique())))
        ax.set_title(f"{batch} / {model} / train n={rows}, 5-fold CV")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    path = save_fig(fig, f"{batch}_ablation", output_dir)
    plt.close(fig)
    return path


def record_dimensions(data, X_train, y_train, batch, results_dir="reports/results"):
    """Descriptive full-train refits, separate from CV; never fit on validation/test."""
    rows, cache = [], {}
    for row in data.to_dict("records"):
        config = json.loads(row["config"])
        key = json.dumps({k: v for k, v in config.items() if k not in ("model", "model_params")}, sort_keys=True)
        if key not in cache:
            prep = build_pipeline(config)[:-1]
            start = perf_counter()
            matrix = prep.fit_transform(X_train, y_train)
            cache[key] = (matrix.shape[1], perf_counter() - start)
        width, elapsed = cache[key]
        rows.append({"batch": batch, "config_hash": row["config_hash"], "model": row["model"],
                     "n_rows": len(y_train), "n_features": width, "preprocessing_fit_time_s": elapsed,
                     "scope": "descriptive full-train fit_transform; not a CV fold mean"})
    folder = Path(results_dir) / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    dims = pd.DataFrame(rows)
    dims.to_csv(folder / f"{batch}_dimensions.csv", index=False)
    summary = data.merge(dims, on=["batch", "config_hash", "model", "n_rows"], validate="one_to_one")
    summary.to_csv(folder / f"{batch}_summary.csv", index=False)
    return summary
