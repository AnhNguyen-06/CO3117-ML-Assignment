# modules/tabnet_pipeline.py
import json
import math
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from modules.cleaning import CATEGORY_COLS, clean
from modules.missing import make_numeric_imputer


@dataclass
class TabnetDataBundle:
    """Bundle of data and input metadata for TabNet (E7)."""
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


TabNetDataBundle = TabnetDataBundle  # Alias to support imports


def _clean_str_series(series: pd.Series, missing_token: str) -> pd.Series:
    mask_na = series.isna()
    s_str = series.astype(object).astype(str).str.replace(r"\.0$", "", regex=True)
    return s_str.where(~mask_na, other=missing_token)


def load_kick_split(
    split_json_path: str = "configs/split_kick.json",
    expected_n_rows: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    with Path(split_json_path).open(encoding="utf-8") as f:
        info = json.load(f)

    n_rows = info["n_rows"]
    if expected_n_rows is not None and expected_n_rows != n_rows:
        raise ValueError(f"Row count ({expected_n_rows}) does not match n_rows ({n_rows}) in {split_json_path}.")

    test_idx = np.asarray(info["test_idx"], dtype=np.int64)
    if len(test_idx) != int(info["n_test"]):
        raise ValueError(f"Length of test_idx ({len(test_idx)}) differs from n_test ({info['n_test']}).")

    is_test = np.zeros(n_rows, dtype=bool)
    is_test[test_idx] = True
    train_idx = np.flatnonzero(~is_test).astype(np.int64)
    return train_idx, test_idx, info


class TabNetPreprocessor:
    """Minimal preprocessing: median imputation, standardization, and categorical indexing."""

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
        self.imputer = make_numeric_imputer("median")
        self.scaler = StandardScaler()
        self.cat_vocab: Dict[str, Dict[str, int]] = {}
        self.feature_names: List[str] = []
        self.cat_idxs: List[int] = []
        self.cat_dims: List[int] = []
        self.cat_emb_dim: List[int] = []

    def fit(self, df_train: pd.DataFrame) -> "TabNetPreprocessor":
        raw_num = df_train.select_dtypes(include=[np.number]).columns.tolist()
        self.num_cols = [c for c in raw_num if c not in CATEGORY_COLS]
        self.cat_cols = [
            c for c in df_train.columns
            if c not in self.num_cols and not pd.api.types.is_datetime64_any_dtype(df_train[c])
        ]

        self.indicator_cols = [c for c in self.num_cols if df_train[c].isna().any()]
        if self.num_cols:
            num_imp = self.imputer.fit_transform(df_train[self.num_cols])
            self.scaler.fit(num_imp)

        self.cat_vocab = {}
        self.cat_dims = []
        self.cat_emb_dim = []
        for col in self.cat_cols:
            s = _clean_str_series(df_train[col], self.missing_token)
            counts = s.value_counts(dropna=False)
            valid_cats = [
                cat for cat, cnt in counts.items()
                if cnt >= self.min_cat_freq or (self.always_keep_missing_level and cat == self.missing_token)
            ]
            if self.always_keep_missing_level and self.missing_token not in valid_cats:
                valid_cats.append(self.missing_token)

            vocab = {cat: idx + 1 for idx, cat in enumerate(valid_cats)}
            self.cat_vocab[col] = vocab
            n_levels = len(valid_cats) + 1
            self.cat_dims.append(n_levels)
            self.cat_emb_dim.append(min(8, math.ceil(n_levels / 2)))

        ind_names = [f"{c}_missing" for c in self.indicator_cols]
        self.feature_names = self.num_cols + ind_names + self.cat_cols
        offset = len(self.num_cols) + len(ind_names)
        self.cat_idxs = list(range(offset, offset + len(self.cat_cols)))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        if self.num_cols:
            num_imp = self.imputer.transform(df[self.num_cols])
            blocks.append(self.scaler.transform(num_imp).astype(np.float32))

        if self.indicator_cols:
            blocks.append(df[self.indicator_cols].isna().astype(np.float32).to_numpy())

        if self.cat_cols:
            cat_arrays = [
                _clean_str_series(df[col], self.missing_token)
                .map(self.cat_vocab[col])
                .fillna(0)
                .astype(np.float32)
                .to_numpy()
                for col in self.cat_cols
            ]
            blocks.append(np.column_stack(cat_arrays))

        X_out = np.hstack(blocks).astype(np.float32)
        if np.isnan(X_out).any():
            raise RuntimeError("TabNetPreprocessor output still contains NaN values.")
        return X_out

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        return self.fit(df_train).transform(df_train)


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
    if target_col not in raw_df.columns:
        raise KeyError(f"Column '{target_col}' not found.")

    y_all = pd.to_numeric(raw_df[target_col], errors="raise").to_numpy(dtype=np.int64)
    X_all = clean(
        raw_df.drop(columns=[target_col]),
        zero_price_as_missing=zero_price_as_missing,
        drop_sparse=drop_sparse,
    )
    train_idx, test_idx, split_info = load_kick_split(split_json_path, len(X_all))

    X_train_full = X_all.iloc[train_idx].reset_index(drop=True)
    y_train_full = y_all[train_idx]
    X_tr_df, X_val_df, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_size, stratify=y_train_full, random_state=seed
    )

    prep = TabNetPreprocessor(min_cat_freq=10)
    X_tr = prep.fit_transform(X_tr_df)
    X_val = prep.transform(X_val_df)
    X_te = prep.transform(X_all.iloc[test_idx].reset_index(drop=True)) if include_test else None
    y_te = y_all[test_idx] if include_test else None

    return TabnetDataBundle(
        X_train=X_tr, y_train=y_tr, X_val=X_val, y_val=y_val,
        X_test=X_te, y_test=y_te, feature_names=prep.feature_names,
        cat_idxs=prep.cat_idxs, cat_dims=prep.cat_dims,
        cat_emb_dim=prep.cat_emb_dim, cat_vocab=prep.cat_vocab,
    )


def build_tabnet_classifier(bundle: TabnetDataBundle, cfg: Optional[Dict[str, Any]] = None):
    """Initialize a TabNetClassifier with customizable configuration parameters."""
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier

    cfg = cfg or {}
    emb_mode = cfg.get("cat_emb_dim_mode", "auto")
    cat_emb_dim = (
        bundle.cat_emb_dim if emb_mode == "auto" else [int(emb_mode)] * len(bundle.cat_dims)
    )
    return TabNetClassifier(
        n_d=int(cfg.get("n_d", 16)),
        n_a=int(cfg.get("n_a", 16)),
        n_steps=int(cfg.get("n_steps", 4)),
        gamma=float(cfg.get("gamma", 1.5)),
        lambda_sparse=float(cfg.get("lambda_sparse", 1e-4)),
        cat_idxs=bundle.cat_idxs,
        cat_dims=bundle.cat_dims,
        cat_emb_dim=cat_emb_dim,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": float(cfg.get("lr", 0.02))},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={
            "step_size": int(cfg.get("step_size", 10)),
            "gamma": float(cfg.get("scheduler_gamma", 0.9)),
        },
        seed=int(cfg.get("seed", 42)),
        device_name=str(cfg.get("device_name", "cpu")),
        verbose=int(cfg.get("verbose", 0)),
    )


def count_tabnet_params(clf: Any) -> Dict[str, int]:
    """Count the parameters in model.network in detail (BA-3.4)."""
    net = clf.network
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    emb = sum(p.numel() for p in net.embedder.parameters()) if hasattr(net, "embedder") else 0
    return {
        "total_params": total,
        "trainable_params": trainable,
        "embedding_params": emb,
        "encoder_head_params": total - emb,
    }


def train_tabnet(
    bundle: TabnetDataBundle,
    cfg: Optional[Dict[str, Any]] = None,
    eval_metric: Optional[List[str]] = None,
) -> Tuple[Any, float]:
    """Train the model in a single run using the provided configuration."""
    cfg = cfg or {}
    clf = build_tabnet_classifier(bundle, cfg)
    t0 = time.perf_counter()
    clf.fit(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        eval_set=[(bundle.X_val, bundle.y_val)],
        eval_name=["valid"],
        eval_metric=eval_metric or ["auc"],
        max_epochs=int(cfg.get("max_epochs", 60)),
        patience=int(cfg.get("patience", 10)),
        batch_size=int(cfg.get("batch_size", 1024)),
        virtual_batch_size=int(cfg.get("virtual_batch_size", 128)),
        weights=int(cfg.get("weights", 1)),
    )
    return clf, time.perf_counter() - t0