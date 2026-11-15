"""Leakage-safe train/validation preparation for the TabNet pipeline."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from modules.cleaning import CATEGORY_COLS, clean
from modules.tabnet_split import split_kick_indices


@dataclass
class TabnetDataBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: Optional[np.ndarray]
    y_test: Optional[np.ndarray]
    feature_names: List[str]
    cat_idxs: List[int]
    cat_dims: List[int]
    cat_emb_dim: List[int]
    cat_vocab: Dict[str, Dict[str, int]]


def _clean_str_series(series: pd.Series, missing_token: str) -> pd.Series:
    mask_na = series.isna()
    values = series.astype(object).astype(str).str.replace(r"\.0$", "", regex=True)
    return values.where(~mask_na, other=missing_token)


class TabNetPreprocessor:
    """Fit imputers, scaling and category vocabularies on training rows only."""

    def __init__(
        self,
        min_cat_freq: int = 10,
        missing_token: str = "__MISSING__",
        always_keep_missing_level: bool = True,
    ):
        self.min_cat_freq = min_cat_freq
        self.missing_token = missing_token
        self.always_keep_missing_level = always_keep_missing_level
        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.indicator_cols: List[str] = []
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.cat_vocab: Dict[str, Dict[str, int]] = {}
        self.feature_names: List[str] = []
        self.cat_idxs: List[int] = []
        self.cat_dims: List[int] = []
        self.cat_emb_dim: List[int] = []

    def fit(self, df_train: pd.DataFrame) -> "TabNetPreprocessor":
        raw_num = df_train.select_dtypes(include=[np.number]).columns.tolist()
        self.num_cols = [col for col in raw_num if col not in CATEGORY_COLS]
        self.cat_cols = [
            col for col in df_train.columns
            if col not in self.num_cols
            and not pd.api.types.is_datetime64_any_dtype(df_train[col])
        ]

        self.indicator_cols = [col for col in self.num_cols if df_train[col].isna().any()]
        if self.num_cols:
            numeric = self.imputer.fit_transform(df_train[self.num_cols])
            self.scaler.fit(numeric)

        self.cat_vocab = {}
        self.cat_dims = []
        self.cat_emb_dim = []
        for col in self.cat_cols:
            values = _clean_str_series(df_train[col], self.missing_token)
            counts = values.value_counts(dropna=False)
            kept = [
                category for category, count in counts.items()
                if count >= self.min_cat_freq
                or (self.always_keep_missing_level and category == self.missing_token)
            ]
            if self.always_keep_missing_level and self.missing_token not in kept:
                kept.append(self.missing_token)

            # Index zero is reserved for rare and unseen categories.
            self.cat_vocab[col] = {category: idx + 1 for idx, category in enumerate(kept)}
            n_levels = len(kept) + 1
            self.cat_dims.append(n_levels)
            self.cat_emb_dim.append(min(8, math.ceil(n_levels / 2)))

        indicator_names = [f"{col}_missing" for col in self.indicator_cols]
        self.feature_names = self.num_cols + indicator_names + self.cat_cols
        first_cat_idx = len(self.num_cols) + len(indicator_names)
        self.cat_idxs = list(range(first_cat_idx, first_cat_idx + len(self.cat_cols)))
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        blocks = []
        if self.num_cols:
            numeric = self.imputer.transform(frame[self.num_cols])
            blocks.append(self.scaler.transform(numeric).astype(np.float32))
        if self.indicator_cols:
            indicators = frame[self.indicator_cols].isna().astype(np.float32).to_numpy()
            blocks.append(indicators)
        if self.cat_cols:
            categories = []
            for col in self.cat_cols:
                values = _clean_str_series(frame[col], self.missing_token)
                mapped = values.map(self.cat_vocab[col]).fillna(0).astype(np.float32)
                categories.append(mapped.to_numpy())
            blocks.append(np.column_stack(categories))

        if not blocks:
            raise ValueError("TabNet preprocessing found no usable feature columns.")
        output = np.hstack(blocks).astype(np.float32)
        if not np.isfinite(output).all():
            raise RuntimeError("TabNet preprocessing produced non-finite values.")
        return output

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        return self.fit(df_train).transform(df_train)


def _prepare_tabnet_inputs(
    raw_df: pd.DataFrame,
    target_col: str,
    split_json_path: str,
    val_size: float,
    seed: int,
    zero_price_as_missing: bool,
    drop_sparse: bool,
):
    if target_col not in raw_df.columns:
        raise KeyError(f"Cannot find column '{target_col}' in DataFrame.")
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1.")

    y_all = pd.to_numeric(raw_df[target_col], errors="raise").to_numpy(dtype=np.int64)
    if not set(np.unique(y_all)) <= {0, 1}:
        raise ValueError("TabNet target must contain only labels 0 and 1.")
    X_all = clean(
        raw_df.drop(columns=[target_col]),
        zero_price_as_missing=zero_price_as_missing,
        drop_sparse=drop_sparse,
    )
    train_idx, val_idx, test_idx, split_info = split_kick_indices(
        y_all,
        split_json_path=split_json_path,
        val_size=val_size,
        seed=seed,
    )
    return X_all, y_all, train_idx, val_idx, test_idx, split_info


def prepare_tabnet_data(
    raw_df: pd.DataFrame,
    target_col: str = "IsBadBuy",
    split_json_path: str = "configs/split_kick.json",
    val_size: float = 0.10,
    seed: int = 42,
    zero_price_as_missing: bool = True,
    drop_sparse: bool = False,
    include_test: bool = False,
) -> TabnetDataBundle:
    X_all, y_all, train_idx, val_idx, test_idx, split_info = _prepare_tabnet_inputs(
        raw_df,
        target_col,
        split_json_path,
        val_size,
        seed,
        zero_price_as_missing,
        drop_sparse,
    )

    # Avoid inspecting test labels before the final evaluation stage (W5).
    if include_test and "n_test_positive" in split_info:
        actual_pos = int(y_all[test_idx].sum())
        if actual_pos != int(split_info["n_test_positive"]):
            raise ValueError("The target labels do not match the committed test split.")

    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    X_val = X_all.iloc[val_idx].reset_index(drop=True)
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]

    preprocessor = TabNetPreprocessor(min_cat_freq=10)
    X_train_array = preprocessor.fit_transform(X_train)
    X_val_array = preprocessor.transform(X_val)

    X_test_array = y_test = None
    if include_test:
        X_test = X_all.iloc[test_idx].reset_index(drop=True)
        X_test_array = preprocessor.transform(X_test)
        y_test = y_all[test_idx]

    return TabnetDataBundle(
        X_train=X_train_array,
        y_train=np.asarray(y_train, dtype=np.int64),
        X_val=X_val_array,
        y_val=np.asarray(y_val, dtype=np.int64),
        X_test=X_test_array,
        y_test=y_test,
        feature_names=preprocessor.feature_names,
        cat_idxs=preprocessor.cat_idxs,
        cat_dims=preprocessor.cat_dims,
        cat_emb_dim=preprocessor.cat_emb_dim,
        cat_vocab=preprocessor.cat_vocab,
    )
