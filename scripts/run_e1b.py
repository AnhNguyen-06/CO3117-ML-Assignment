"""Execute E1b benchmark: numerical imputation recovery on artificially masked cells.

Owner: Thành (TH-3.4)
Outputs:
  - reports/results/E1b.csv
  - reports/figures/E1b_recovery_rmse.png
"""

import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from modules.cleaning import clean
from modules.config import load_config
from modules.data_download import fetch_dataset, holdout_split, load_kick
from modules.missing import plot_e1b_recovery, run_e1b_benchmark


def main():
    cfg = load_config("configs/kick.yaml")
    data_path = fetch_dataset(cfg["dataset"])
    X, y = load_kick(data_path)
    train_idx, _ = holdout_split(y)
    X_train = clean(X.iloc[train_idx].copy(), zero_price_as_missing=True)

    print("Running E1b numerical imputation recovery benchmark (10,000 samples, 3 seeds)...")
    df_results = run_e1b_benchmark(
        X=X_train,
        n_sample=10000,
        seeds=(42, 123, 2026),
        drop_rates=(0.10, 0.30),
        eval_cols=("VehOdo", "WarrantyCost"),
        feature_cols=("VehYear", "VehicleAge", "VehOdo", "VehBCost", "WarrantyCost"),
        imputers=("mean", "median", "knn", "iterative"),
    )

    out_csv = Path("reports/results/E1b.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(out_csv, index=False)
    print(f"Saved benchmark results to {out_csv}")
    print(df_results)

    out_fig = Path("reports/figures/E1b_recovery_rmse.png")
    fig, _ = plot_e1b_recovery(df_results, output_path=out_fig)
    print(f"Saved figure to {out_fig}")


if __name__ == "__main__":
    main()
