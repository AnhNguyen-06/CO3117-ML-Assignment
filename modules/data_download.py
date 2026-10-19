"""Download the Kick dataset, load it, and hold out the official test split.

The test split is made once (stratified, 20%, seed 2026) and its row positions are committed in
configs/split_kick.json. Everything else reads that file, so every member and every run sees the same test set.
Run `python -m modules.data_download` from the repo root to download, check and (only if missing) create the split.
"""
from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS_CONFIG = REPO_ROOT / "configs" / "datasets.yaml"
DATA_DIR = REPO_ROOT / "data"
SPLIT_PATH = REPO_ROOT / "configs" / "split_kick.json"
DOWNLOAD_TIMEOUT_S = 60
CHUNK_BYTES = 1 << 20


def dataset_spec(name: str, config_path: Path | str = DATASETS_CONFIG) -> dict:
    """Return the entry for `name` in datasets.yaml."""
    with open(config_path, encoding="utf-8") as f:
        specs = yaml.safe_load(f)
    if name not in specs:
        raise KeyError(f"Dataset '{name}' is not in {config_path}; known: {sorted(specs)}")
    return specs[name]


def sha256_of(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    """Stream `url` into `dest` through a .part file, so an interrupted download never looks complete."""
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp, open(part, "wb") as out:
            for chunk in iter(lambda: resp.read(CHUNK_BYTES), b""):
                out.write(chunk)
    except (urllib.error.URLError, TimeoutError) as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {url}: {e}") from e
    part.replace(dest)


def fetch_dataset(name: str, config_path: Path | str = DATASETS_CONFIG, data_dir: Path | str = DATA_DIR) -> Path:
    """Download dataset `name` into data/ unless a copy with the right sha256 is already there. Returns its path."""
    spec = dataset_spec(name, config_path)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / spec["filename"]
    if path.exists():
        actual = sha256_of(path)
        if actual != spec["sha256"]:
            raise ValueError(f"{path} has sha256 {actual}, expected {spec['sha256']}. Delete it and run again.")
        return path
    _download(spec["url"], path)
    actual = sha256_of(path)
    if actual != spec["sha256"]:
        path.unlink()
        raise ValueError(
            f"sha256 mismatch for {spec['url']}: expected {spec['sha256']}, got {actual}. "
            "The file was deleted; do not continue on an unknown file."
        )
    return path


def load_kick(path: Path | str, config_path: Path | str = DATASETS_CONFIG) -> tuple[pd.DataFrame, pd.Series]:
    """Read the Kick parquet. Returns X (32 feature columns) and y (int 0/1), both with a fresh 0..n-1 index."""
    spec = dataset_spec("kick", config_path)
    df = pd.read_parquet(path).reset_index(drop=True)
    target = spec["target"]
    if target not in df.columns:
        raise ValueError(f"Column {target} not found in {path}")
    y = df[target].astype(str).astype(int).rename(target)  # stored as category with levels '0', '1'
    X = df.drop(columns=[target])
    checks = {
        "rows": (len(df), spec["n_rows"]),
        "feature columns": (X.shape[1], spec["n_features"]),
        "positive labels": (int(y.sum()), spec["n_positive"]),
    }
    for what, (got, expected) in checks.items():
        if got != expected:
            raise ValueError(f"{path}: expected {expected} {what}, found {got}")
    if not set(y.unique()) <= {0, 1}:
        raise ValueError(f"{target} has values other than 0/1: {sorted(y.unique())}")
    return X, y


def create_split_file(y: pd.Series, test_size: float = 0.2, seed: int = 2026, path: Path | str = SPLIT_PATH) -> Path:
    """Make the one-time stratified test split and save its row positions. Refuses to overwrite an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; the official test split is made once. Delete it by hand only "
                              "if the whole team agrees to a new test set.")
    _, test_idx = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    record = {
        "dataset": "kick",
        "method": "sklearn train_test_split, stratified on the label",
        "test_size": test_size,
        "seed": seed,
        "n_rows": int(len(y)),
        "n_test": int(len(test_idx)),
        "n_test_positive": int(np.asarray(y)[test_idx].sum()),
        "test_idx": sorted(int(i) for i in test_idx),
    }
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path


def holdout_split(y: pd.Series, path: Path | str = SPLIT_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) as row positions (use with .iloc), read from the committed split file.

    Pass y exactly as load_kick returns it: the file stores positions, so filtered or reordered rows would point
    at different cars. The row count and the number of positive labels in the test rows are checked.
    """
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    n = len(y)
    if record["n_rows"] != n:
        raise ValueError(f"{path} was made for {record['n_rows']} rows, but y has {n}")
    test_idx = np.asarray(record["test_idx"], dtype=int)
    if len(test_idx) != record["n_test"] or len(np.unique(test_idx)) != len(test_idx):
        raise ValueError(f"{path}: test_idx is damaged (wrong length or duplicates)")
    if test_idx.min() < 0 or test_idx.max() >= n:
        raise ValueError(f"{path}: test_idx has positions outside 0..{n - 1}")
    n_test_positive = int(np.asarray(y)[test_idx].sum())
    if n_test_positive != record["n_test_positive"]:
        raise ValueError(f"{path}: the test rows hold {n_test_positive} positive labels in y, but "
                         f"{record['n_test_positive']} when the split was made; pass y unchanged from load_kick")
    is_test = np.zeros(n, dtype=bool)
    is_test[test_idx] = True
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


if __name__ == "__main__":
    kick_path = fetch_dataset("kick")
    X, y = load_kick(kick_path)
    if not SPLIT_PATH.exists():
        print("Created", create_split_file(y))
    train_idx, test_idx = holdout_split(y)
    print(f"{kick_path.name}: {X.shape[0]} rows, {X.shape[1]} features, positive rate {y.mean():.3%}")
    print(f"train {len(train_idx)} ({y.iloc[train_idx].mean():.3%} positive), "
          f"test {len(test_idx)} ({y.iloc[test_idx].mean():.3%} positive)")
