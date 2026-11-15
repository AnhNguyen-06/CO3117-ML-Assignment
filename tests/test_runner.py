"""run_batch, CSV layout, reruns, grid expansion and E5 files, on a small synthetic table shaped like Kick."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from modules import experiment_runner, pipeline_slots
from modules.experiment_runner import COLUMNS, METRICS, config_hash, expand_grid, load_results, run_batch
from synthetic_kick import N_ROWS, kick_like


def test_run_batch_writes_one_row_per_config(cfg, tmp_path):
    X, y = kick_like()
    df = run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)
    raw = pd.read_csv(tmp_path / "T.csv")
    assert list(raw.columns) == COLUMNS
    assert len(df) == 2 and df["config_hash"].is_unique
    assert set(df["model"]) == {"logreg", "dummy"}
    for m in METRICS:
        assert df[f"{m}_mean"].between(0, 1).all()
    assert (df["n_rows"] == N_ROWS).all() and (df["n_folds"] == 3).all()
    logreg = df.set_index("model").loc["logreg"]
    assert logreg["roc_auc_mean"] > 0.6  # the synthetic label depends on missing WheelType
    assert "ConvergenceWarning" not in str(logreg["notes"])


def test_rerun_skips_done_configs_and_force_appends(cfg, tmp_path):
    X, y = kick_like()
    run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)
    run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert len(pd.read_csv(tmp_path / "T.csv")) == 2
    run_batch("T", cfg, X, y, run_by="test", force=True, results_dir=tmp_path)
    assert len(pd.read_csv(tmp_path / "T.csv")) == 4
    assert len(load_results("T", tmp_path)) == 2


def test_missing_module_falls_back_and_notes_the_slot(cfg, tmp_path, no_cleaning):
    X, y = kick_like()
    df = run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert df["notes"].str.contains("fallback: clean").all()


def test_expand_grid_union_dedupes_and_validates(cfg):
    cfg["grid"]["U"] = [{"scaler": ["standard", "none"]}, {"scaler": ["standard"], "pca_variance": [None, 0.9]}]
    configs = expand_grid("U", cfg)
    assert len(configs) == 3  # standard + no PCA appears twice
    assert all(c["model"] == "logreg" for c in configs)
    cfg["grid"]["bad"] = {"scalr": ["none"]}
    with pytest.raises(ValueError, match="Unknown config keys"):
        expand_grid("bad", cfg)
    cfg["grid"]["bad"] = {"scaler": "none"}
    with pytest.raises(ValueError, match="must be lists"):
        expand_grid("bad", cfg)


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})


def test_e5_per_model_file_and_e5final_top3(cfg, tmp_path):
    X, y = kick_like()
    cfg["models"] = {"logreg": {"C": [0.01, 0.1, 1, 10], "class_weight": [None]}}
    run_batch("E5-logreg", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert (tmp_path / "E5-logreg.csv").exists() and len(load_results("E5", tmp_path)) == 4
    final = expand_grid("E5final-logreg", cfg, tmp_path)
    best = load_results("E5-logreg", tmp_path).nlargest(3, "f1_macro_mean")
    assert [c["model_params"] for c in final] == [json.loads(c)["model_params"] for c in best["config"]]


def test_models_block_routes_pipeline_keys(cfg, tmp_path):
    X, y = kick_like()
    cfg["models"] = {"logreg": {"C": [0.1, 1], "subsample": [500]}}
    configs = expand_grid("E5-logreg", cfg)
    assert [c["model_params"] for c in configs] == [{"C": 0.1}, {"C": 1}]
    assert all(c["subsample"] == 500 for c in configs)
    run_batch("E5-logreg", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert all(c["subsample"] == 500 for c in expand_grid("E5final-logreg", cfg, tmp_path))


def test_max_rows_refuses_large_training_set(cfg, tmp_path):
    X, y = kick_like(n=200)
    cfg["grid"]["S"] = {"model": ["knn"]}
    entry = pipeline_slots.collect_models()["knn"]
    entry["max_rows"] = 100  # a slow model can cap its training rows; the runner then asks for subsample
    try:
        with pytest.raises(ValueError, match="subsample"):
            run_batch("S", cfg, X, y, run_by="test", results_dir=tmp_path)
        cfg["grid"]["S"] = {"model": ["knn"], "subsample": [90]}
        df = run_batch("S", cfg, X, y, run_by="test", results_dir=tmp_path)
        assert df["n_rows"].tolist() == [90] and "subsample" in df["notes"][0]
    finally:
        del entry["max_rows"]


def test_refuses_whole_dataset(cfg, tmp_path):
    X, y = kick_like(n=72983)
    with pytest.raises(ValueError, match="training rows"):
        run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)


def test_fallback_rows_rerun_once_the_module_is_present(cfg, tmp_path, monkeypatch):
    """A row made with the fallback cleaning is redone, without force, after modules/cleaning.py lands."""
    X, y = kick_like()
    real = pipeline_slots.optional_attr
    monkeypatch.setattr(pipeline_slots, "optional_attr",
                        lambda module, attr: None if module == "cleaning" else real(module, attr))
    run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)

    def fake_clean(X, zero_price_as_missing, drop_sparse):
        return X.drop(columns=["WheelTypeID"])
    monkeypatch.setattr(pipeline_slots, "optional_attr",
                        lambda module, attr: fake_clean if module == "cleaning" else real(module, attr))
    df = run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert len(pd.read_csv(tmp_path / "T.csv")) == 4  # old rows kept, new rows appended
    assert len(df) == 2 and not df["notes"].fillna("").str.contains(r"fallback: (?:[a-z_]+, )*clean\b").any()
    run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert len(pd.read_csv(tmp_path / "T.csv")) == 4  # nothing left to redo


class WeightRecorder(LogisticRegression):
    """LogisticRegression that keeps the sample_weight each fit received."""
    seen: list = []

    def fit(self, X, y, sample_weight=None):
        WeightRecorder.seen.append(None if sample_weight is None else np.asarray(sample_weight))
        return super().fit(X, y, sample_weight=sample_weight)


def test_fit_params_reach_the_model_in_every_fold(cfg, tmp_path, monkeypatch):
    """The MODELS "fit_params" hook (MLP sample_weight) is sliced to each fold's training rows."""
    X, y = kick_like()
    registry = {"rec": {"make": lambda: WeightRecorder(max_iter=2000), "dense": False, "nan_ok": False,
                        "score": "proba",
                        "fit_params": lambda y: {"model__sample_weight": compute_sample_weight("balanced", y)}}}
    monkeypatch.setattr(experiment_runner, "collect_models", lambda: registry)
    WeightRecorder.seen = []
    cfg["grid"]["W"] = {"model": ["rec"]}
    run_batch("W", cfg, X, y, run_by="test", results_dir=tmp_path)
    assert len(WeightRecorder.seen) == cfg["cv"]["n_splits"]
    fold_rows = len(y) - len(y) // cfg["cv"]["n_splits"]
    for w in WeightRecorder.seen:
        assert w is not None and abs(len(w) - fold_rows) <= 1 and len(np.unique(w)) == 2
