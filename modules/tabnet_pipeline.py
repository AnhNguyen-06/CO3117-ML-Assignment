"""TabNet model construction and training."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
from pytorch_tabnet.callbacks import Callback
from pytorch_tabnet.tab_model import TabNetClassifier

from modules.evaluation import test_scores
from modules.tabnet_data import TabnetDataBundle, prepare_tabnet_data

DEFAULT_TABNET_CONFIG = {
    "n_d": 16,
    "n_a": 16,
    "n_steps": 4,
    "gamma": 1.5,
    "lambda_sparse": 1e-4,
    "lr": 0.02,
    "scheduler_step_size": 10,
    "scheduler_gamma": 0.9,
    "batch_size": 1024,
    "virtual_batch_size": 128,
    "max_epochs": 60,
    "patience": 10,
    "seed": 42,
    "weights": 1,
    "cat_emb_dim_override": None,
}


class EpochTimer(Callback):
    """Capture wall time for each training epoch."""

    def __init__(self):
        self.epoch_seconds = []
        self._epoch_started = None

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_started = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if self._epoch_started is not None:
            self.epoch_seconds.append(perf_counter() - self._epoch_started)


def make_tabnet(bundle: TabnetDataBundle, config: dict | None = None) -> TabNetClassifier:
    config = {**DEFAULT_TABNET_CONFIG, **(config or {})}
    embedding_dim = config["cat_emb_dim_override"]
    if embedding_dim is None:
        embedding_dim = bundle.cat_emb_dim

    return TabNetClassifier(
        cat_idxs=bundle.cat_idxs,
        cat_dims=bundle.cat_dims,
        cat_emb_dim=embedding_dim,
        n_d=int(config["n_d"]),
        n_a=int(config["n_a"]),
        n_steps=int(config["n_steps"]),
        gamma=float(config["gamma"]),
        lambda_sparse=float(config["lambda_sparse"]),
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": float(config["lr"])},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={
            "step_size": int(config["scheduler_step_size"]),
            "gamma": float(config["scheduler_gamma"]),
        },
        seed=int(config["seed"]),
        device_name="cpu",
        verbose=0,
    )


def train_tabnet(
    bundle: TabnetDataBundle,
    config: dict | None = None,
    *,
    weights: int | dict = 1,
) -> tuple[TabNetClassifier, dict]:
    """Fit on the training partition and select the best epoch by validation AUC."""
    config = {**DEFAULT_TABNET_CONFIG, **(config or {})}
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = make_tabnet(bundle, config)
    timer = EpochTimer()
    started = perf_counter()
    model.fit(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        eval_set=[(bundle.X_train, bundle.y_train), (bundle.X_val, bundle.y_val)],
        eval_name=["train", "valid"],
        eval_metric=["auc"],
        max_epochs=int(config["max_epochs"]),
        patience=int(config["patience"]),
        batch_size=int(config["batch_size"]),
        virtual_batch_size=int(config["virtual_batch_size"]),
        num_workers=0,
        drop_last=False,
        weights=weights,
        callbacks=[timer],
    )
    fit_time_s = perf_counter() - started

    # pytorch-tabnet exposes History (subscriptable), not a plain dict.
    valid_auc = model.history["valid_auc"]
    if not valid_auc:
        raise RuntimeError("TabNet did not record validation AUC in model.history.")

    valid_proba = model.predict_proba(bundle.X_val)[:, 1]
    valid_pred = (valid_proba >= 0.5).astype(np.int64)
    metrics = test_scores(bundle.y_val, valid_pred, valid_proba)
    info = {
        "metrics": metrics,
        "fit_time_s": fit_time_s,
        "epoch_seconds": timer.epoch_seconds,
        "epochs_run": len(timer.epoch_seconds),
        "best_valid_auc": float(max(valid_auc)),
    }
    return model, info


__all__ = [
    "DEFAULT_TABNET_CONFIG",
    "TabnetDataBundle",
    "make_tabnet",
    "prepare_tabnet_data",
    "train_tabnet",
]
