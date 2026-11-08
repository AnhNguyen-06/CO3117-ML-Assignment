<<<<<<< HEAD
from typing import Any
from sklearn.base import BaseEstimator
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

def make_numeric_imputer(name: str = "mean", add_indicator: bool = False) -> BaseEstimator:
=======
import time
from pathlib import Path
from typing import Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer


def make_numeric_imputer(name: str = "mean", add_indicator: bool = False, random_state: int = 42) -> BaseEstimator:
>>>>>>> origin/main
    if name == "mean":
        return SimpleImputer(strategy="mean", add_indicator=add_indicator)
    if name == "median":
        return SimpleImputer(strategy="median", add_indicator=add_indicator)
    if name == "knn":
        return KNNImputer(n_neighbors=5, add_indicator=add_indicator)
    if name == "iterative":
        return IterativeImputer(
            max_iter=10,
<<<<<<< HEAD
            random_state=42,
=======
            random_state=random_state,
>>>>>>> origin/main
            add_indicator=add_indicator,
        )
    raise ValueError(f"Unknown numeric imputer strategy: '{name}'")

<<<<<<< HEAD
=======

>>>>>>> origin/main
def make_categorical_imputer(name: str = "constant_missing") -> BaseEstimator:
    if name == "constant_missing":
        return SimpleImputer(strategy="constant", fill_value="Missing")
    if name == "most_frequent":
        return SimpleImputer(strategy="most_frequent")
<<<<<<< HEAD
    raise ValueError(f"Unknown categorical imputer strategy: '{name}'")
=======
    raise ValueError(f"Unknown categorical imputer strategy: '{name}'")


def run_e1b_benchmark(
    X: pd.DataFrame,
    n_sample: int = 10000,
    seeds: Sequence[int] = (42, 123, 2026),
    drop_rates: Sequence[float] = (0.10, 0.30),
    eval_cols: Sequence[str] = ("VehOdo", "WarrantyCost"),
    feature_cols: Sequence[str] = ("VehYear", "VehicleAge", "VehOdo", "VehBCost", "WarrantyCost"),
    imputers: Sequence[str] = ("mean", "median", "knn", "iterative"),
) -> pd.DataFrame:
    """Benchmark numerical imputer recovery error (NRMSE) on artificially masked cells.

    Takes a subsample of X, masks drop_rates of eval_cols with NaN across multiple seeds,
    fits each imputer on feature_cols, and calculates NRMSE on the masked entries.
    """
    valid_cols = [c for c in feature_cols if c in X.columns]
    data = X[valid_cols].dropna().copy()
    if len(data) > n_sample:
        data = data.sample(n=n_sample, random_state=seeds[0]).copy()

    records = []
    for drop_rate in drop_rates:
        for imp_name in imputers:
            seed_nrmse = {c: [] for c in eval_cols if c in valid_cols}
            seed_avg = []
            seed_times = []
            for seed in seeds:
                rng = np.random.RandomState(seed)
                corrupted = data.copy()
                masks = {}
                for c in eval_cols:
                    if c in corrupted.columns:
                        mask = rng.rand(len(corrupted)) < drop_rate
                        masks[c] = mask
                        corrupted.loc[mask, c] = np.nan

                imp = make_numeric_imputer(imp_name, random_state=seed)
                t0 = time.time()
                imputed_arr = imp.fit_transform(corrupted)
                elapsed = time.time() - t0
                seed_times.append(elapsed)

                imputed_df = pd.DataFrame(imputed_arr, columns=valid_cols, index=data.index)
                col_nrmses = []
                for c in eval_cols:
                    if c in masks and masks[c].sum() > 0:
                        true_vals = data.loc[masks[c], c]
                        pred_vals = imputed_df.loc[masks[c], c]
                        rmse = np.sqrt(np.mean((pred_vals - true_vals) ** 2))
                        std_val = float(true_vals.std()) if true_vals.std() > 0 else 1.0
                        nrmse = rmse / std_val
                        seed_nrmse[c].append(nrmse)
                        col_nrmses.append(nrmse)
                if col_nrmses:
                    seed_avg.append(float(np.mean(col_nrmses)))

            row = {
                "drop_rate": f"{int(drop_rate * 100)}%",
                "imputer": imp_name,
            }
            for c in eval_cols:
                if c in seed_nrmse and seed_nrmse[c]:
                    row[f"nrmse_{c}_mean"] = round(float(np.mean(seed_nrmse[c])), 4)
                    row[f"nrmse_{c}_std"] = round(float(np.std(seed_nrmse[c], ddof=1)), 4) if len(seed_nrmse[c]) > 1 else 0.0
            row["nrmse_avg_mean"] = round(float(np.mean(seed_avg)), 4) if seed_avg else 0.0
            row["nrmse_avg_std"] = round(float(np.std(seed_avg, ddof=1)), 4) if len(seed_avg) > 1 else 0.0
            row["fit_time_s"] = round(float(np.mean(seed_times)), 3)
            records.append(row)

    return pd.DataFrame(records)


def plot_e1b_recovery(
    df: pd.DataFrame,
    output_path: str | Path = "reports/figures/E1b_recovery_rmse.png",
) -> tuple[plt.Figure, plt.Axes]:
    """Plot bar chart of NRMSE recovery error across drop rates and imputers."""
    drop_rates = df["drop_rate"].unique()
    imputers = df["imputer"].unique()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(imputers))
    width = 0.35

    palette = {"mean": "#94a3b8", "median": "#64748b", "knn": "#2563eb", "iterative": "#16a34a"}

    for i, dr in enumerate(drop_rates):
        sub = df[df["drop_rate"] == dr]
        offset = (i - 0.5) * width
        means = sub["nrmse_avg_mean"].values
        stds = sub["nrmse_avg_std"].values
        colors = [palette.get(imp, "#3b82f6") for imp in sub["imputer"]]
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=f"Missing {dr}", alpha=0.85 - i * 0.15)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Baseline (Mean guess, NRMSE = 1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([imp.upper() for imp in imputers])
    ax.set_ylabel("Normalized RMSE (lower is better)")
    ax.set_title("E1b: Numerical Imputation Recovery Benchmark (3 seeds, mean ± std)")
    ax.legend()
    fig.tight_layout()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    return fig, ax
>>>>>>> origin/main
