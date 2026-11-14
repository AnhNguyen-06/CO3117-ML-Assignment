"""Read the committed holdout and create a stratified train/validation split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def load_kick_split(
    split_json_path: str | Path = "configs/split_kick.json",
    expected_n_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return the train pool, test row indices and split metadata without reading labels."""
    with Path(split_json_path).open(encoding="utf-8") as file:
        info = json.load(file)

    n_rows = int(info["n_rows"])
    if expected_n_rows is not None and expected_n_rows != n_rows:
        raise ValueError(
            f"Expected {expected_n_rows} rows, but {split_json_path} records {n_rows}."
        )

    test_idx = np.asarray(info["test_idx"], dtype=np.int64)
    if test_idx.ndim != 1:
        raise ValueError("Test indices must be one-dimensional.")
    if len(test_idx) != int(info["n_test"]):
        raise ValueError("The number of test indices does not match n_test.")
    if len(np.unique(test_idx)) != len(test_idx):
        raise ValueError("Test indices contain duplicates.")
    if np.any(test_idx < 0) or np.any(test_idx >= n_rows):
        raise ValueError(f"Test indices must be within 0..{n_rows - 1}.")

    is_test = np.zeros(n_rows, dtype=bool)
    is_test[test_idx] = True
    train_pool = np.flatnonzero(~is_test).astype(np.int64)
    return train_pool, test_idx, info


def split_kick_indices(
    y: np.ndarray,
    split_json_path: str | Path = "configs/split_kick.json",
    val_size: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Split only committed train rows into stratified train/validation indices.

    The function uses labels only at train-pool indices. Test indices and labels
    remain untouched until the final evaluation stage.
    """
    y = np.asarray(y, dtype=np.int64).ravel()
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1.")

    train_pool, test_idx, info = load_kick_split(
        split_json_path,
        expected_n_rows=len(y),
    )
    relative_train, relative_val = train_test_split(
        np.arange(len(train_pool)),
        test_size=val_size,
        stratify=y[train_pool],
        random_state=seed,
    )
    train_idx = train_pool[relative_train]
    val_idx = train_pool[relative_val]
    return train_idx, val_idx, test_idx, info


__all__ = ["load_kick_split", "split_kick_indices"]
