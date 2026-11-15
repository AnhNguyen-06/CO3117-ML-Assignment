"""Run only AN1.3 E0/E2/E8 on CPU; resume existing rows, never evaluate holdout."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", choices=["E0", "E2", "E8"], default=["E0", "E2", "E8"])
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Append reruns, retaining previous rows")
    args = parser.parse_args()
    if args.cpu < 1:
        parser.error("--cpu must be positive")
    os.chdir(ROOT)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(args.cpu)
    os.environ["MPLBACKEND"] = "Agg"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    run(args)


def run(args):
    import numpy as np
    import pandas as pd
    import sklearn
    from threadpoolctl import threadpool_limits
    from modules.ablation_artifacts import current_results, plot_batch, record_dimensions
    from modules.config import load_config
    from modules.data_download import fetch_dataset, holdout_split, load_kick, sha256_of
    from modules.experiment_runner import run_batch

    cfg = load_config("configs/kick.yaml")
    X, y = load_kick(fetch_dataset("kick"))
    train, _ = holdout_split(y)
    X_train, y_train = X.iloc[train], y.iloc[train]
    started, batches = perf_counter(), {}
    with threadpool_limits(limits=1):
        for batch in args.batch:
            run_batch(batch, cfg, X_train, y_train, run_by="Quang Anh (CPU; reduced plan)", force=args.force)
            data = current_results(batch, cfg)
            plot_batch(data, batch)
            if batch in ("E2", "E8"):
                record_dimensions(data, X_train, y_train, batch)
            batches[batch] = {"config_hashes": data.config_hash.tolist(), "n_configs": len(data)}
    sources = sorted([*Path("modules").glob("*.py"), Path("configs/kick.yaml"), Path(__file__).relative_to(ROOT)])
    evidence = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "runtime": "local CPU, not Colab",
                "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "cpu_limit": args.cpu, "native_threads": 1, "config": cfg,
                "train_rows": len(train), "train_positions_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
                "holdout_evaluated": False, "elapsed_s": perf_counter() - started, "batches": batches,
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "source_sha256": {str(p).replace("\\", "/"): sha256_of(p) for p in sources}}
    folder = Path("reports/evidence/qa-reduced")
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{stamp}.json"
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Evidence: {path}; elapsed {evidence['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
