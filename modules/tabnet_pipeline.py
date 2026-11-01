import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from modules.cleaning import clean, CATEGORY_COLS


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


@dataclass
class TabNetTrainingResult:
    model: Any
    epoch_seconds: List[float]
    total_seconds: float

    @property
    def mean_epoch_seconds(self) -> float:
        if not self.epoch_seconds:
            return 0.0
        return sum(self.epoch_seconds) / len(self.epoch_seconds)


def _clean_str_series(series: pd.Series, missing_token: str) -> pd.Series:
    mask_na = series.isna()
    s_str = series.astype(object).astype(str)
    s_str = s_str.str.replace(r"\.0$", "", regex=True)
    return s_str.where(~mask_na, other=missing_token)

def load_kick_split(
        split_json_path: str = "configs/split_kick.json",
        expected_n_rows: Optional[int] = None, 
) -> Tuple[np.ndarray, np.ndarray, dict] : 
    
    with Path(split_json_path).open(encoding="utf-8") as f:
        info = json.load(f)

    n_rows = info["n_rows"]
    if expected_n_rows is not None and  expected_n_rows != n_rows:
        raise ValueError(
            f"The expected rows ({expected_n_rows}) do not match with rows in the split json file "
            f"{split_json_path} ({n_rows})."
            )

    test_index = np.asarray(info["test_idx"], dtype=np.int64)
    if test_index.ndim != 1:
        raise ValueError("Test indices must be a one-dimensional array.")
    if len(test_index) != int(info["n_test"]):
        raise ValueError(
            f"Number of test indices ({len(test_index)}) does not match with n_test ({info['n_test']})."
        )
    if len(np.unique(test_index)) != len(test_index):
        raise ValueError("Test indices contain duplicates.")
    if np.any(test_index < 0) or np.any(test_index >= n_rows):
        raise ValueError(f"Test indices must be within 0..{n_rows - 1}.")

    is_test =np.zeros(n_rows, dtype = bool)
    is_test[test_index] = True
    train_index = np.flatnonzero(~is_test).astype(np.int64)

    return train_index, test_index, info

class TabNetPreprocessor:
    def __init__(
        self, min_cat_freq: int = 10, 
        missing_token: str= "__MISSING__", 
        always_keep_missing_level: bool = True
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
        self.num_cols = [c for c in raw_num if c not in CATEGORY_COLS]
        self.cat_cols = [
            c for c in df_train.columns
            if c not in self.num_cols
            and not pd.api.types.is_datetime64_any_dtype(df_train[c])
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
                if cnt >= self.min_cat_freq
                or (self.always_keep_missing_level and cat == self.missing_token)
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
            num_scaled = self.scaler.transform(num_imp).astype(np.float32)
            blocks.append(num_scaled)

        if self.indicator_cols:
            ind_mat = df[self.indicator_cols].isna().astype(np.float32).to_numpy()
            blocks.append(ind_mat)

        if self.cat_cols:
            cat_arrays = []
            for col in self.cat_cols:
                vocab = self.cat_vocab[col]
                s = _clean_str_series(df[col], self.missing_token)
                mapped = s.map(vocab).fillna(0).astype(np.float32).to_numpy()
                cat_arrays.append(mapped)
            blocks.append(np.column_stack(cat_arrays))

        X_out = np.hstack(blocks).astype(np.float32)
        if np.isnan(X_out).any():
            raise RuntimeError("Outputs of TabNetPreprocessor still have NaN.")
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
        raise KeyError(f"Cannot find column '{target_col}' in DataFrame.")

    y_all = pd.to_numeric(raw_df[target_col], errors="raise").to_numpy(dtype=np.int64)
    X_raw = raw_df.drop(columns=[target_col])

    
    X_all = clean(
        X_raw,
        zero_price_as_missing=zero_price_as_missing,
        drop_sparse=drop_sparse,
    )

    train_idx, test_idx, split_info = load_kick_split(
        split_json_path=split_json_path,
        expected_n_rows=len(X_all),
    )

    if "n_test_positive" in split_info:
        actual_pos = int(y_all[test_idx].sum())
        expected_pos = int(split_info["n_test_positive"])
        if actual_pos != expected_pos:
            raise ValueError(
                f"Actual number of positive labels ({actual_pos}) does not match expected ({expected_pos})."
            )

    X_train_full = X_all.iloc[train_idx].reset_index(drop=True)
    y_train_full = y_all[train_idx]

    
    X_tr_df, X_val_df, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        stratify=y_train_full,
        random_state=seed,
    )

    prep = TabNetPreprocessor(min_cat_freq=10)
    X_tr = prep.fit_transform(X_tr_df)
    X_val = prep.transform(X_val_df)

    X_te, y_te = None, None
    if include_test:
        X_test_df = X_all.iloc[test_idx].reset_index(drop=True)
        X_te = prep.transform(X_test_df)
        y_te = y_all[test_idx]

    return TabnetDataBundle(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        X_test=X_te,
        y_test=y_te,
        feature_names=prep.feature_names,
        cat_idxs=prep.cat_idxs,
        cat_dims=prep.cat_dims,
        cat_emb_dim=prep.cat_emb_dim,
        cat_vocab=prep.cat_vocab,
    )


def train_tabnet(
    bundle: TabnetDataBundle,
    max_epochs: int = 60,
    patience: int = 10,
    seed: int = 42,
) -> TabNetTrainingResult:
    
    import time

    import torch
    from pytorch_tabnet.callbacks import Callback
    from pytorch_tabnet.tab_model import TabNetClassifier

    class EpochTimer(Callback):
        def __init__(self) -> None:
            super().__init__()
            self.epoch_seconds: List[float] = []
            self._epoch_started_at: Optional[float] = None

        def on_epoch_begin(self, epoch: int, logs: Optional[dict] = None) -> None:
            self._epoch_started_at = time.perf_counter()

        def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
            if self._epoch_started_at is not None:
                self.epoch_seconds.append(time.perf_counter() - self._epoch_started_at)

    timer = EpochTimer()
    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=4,
        gamma=1.5,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 0.02},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 10, "gamma": 0.9},
        cat_idxs=bundle.cat_idxs,
        cat_dims=bundle.cat_dims,
        cat_emb_dim=bundle.cat_emb_dim,
        seed=seed,
        device_name="cpu",
    )

    start = time.perf_counter()
    model.fit(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        eval_set=[(bundle.X_val, bundle.y_val)],
        eval_name=["valid"],
        eval_metric=["auc"],
        max_epochs=max_epochs,
        patience=patience,
        batch_size=1024,
        virtual_batch_size=128,
        weights=1,
        callbacks=[timer],
    )
    total_seconds = time.perf_counter() - start

    if not timer.epoch_seconds:
        raise RuntimeError("TabNet fit finished without recording any epoch timings.")

    return TabNetTrainingResult(
        model=model,
        epoch_seconds=timer.epoch_seconds,
        total_seconds=total_seconds,
    )




    