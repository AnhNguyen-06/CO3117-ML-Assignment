"""Runner, pipeline slots, scalers and config, on a small synthetic table shaped like Kick."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from modules import pipeline_slots
from modules.config import load_config, set_seed
from modules.experiment_runner import (COLUMNS, METRICS, config_hash, expand_grid, load_results, run_batch)
from modules.scaling_reduction import make_pca, make_scaler

N_ROWS = 2000


def kick_like(n=N_ROWS, seed=0):
    """Numeric prices with zeros and NaN, low- and high-cardinality categories, a WheelTypeID duplicate column."""
    rng = np.random.default_rng(seed)
    price = rng.normal(6000, 1500, n).round()
    price[rng.random(n) < 0.02] = 0
    price[rng.random(n) < 0.02] = np.nan
    wheel = rng.choice(["Alloy", "Covers", None], n, p=[0.5, 0.4, 0.1])
    X = pd.DataFrame({
        "VehOdo": rng.normal(70000, 15000, n),
        "VehicleAge": rng.integers(1, 9, n).astype("uint8"),
        "MMRAcquisitionAuctionAveragePrice": price,
        "WheelType": pd.Categorical(wheel),
        "WheelTypeID": pd.Categorical(np.where(wheel == "Alloy", "1", "2")),
        "Auction": pd.Categorical(rng.choice(["ADESA", "MANHEIM", "OTHER"], n)),
        "Model": pd.Categorical(rng.choice([f"M{i}" for i in range(120)], n)),
    })
    logit = -2 + 2.5 * (wheel == None) + (X["VehOdo"] - 70000) / 30000  # noqa: E711
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="IsBadBuy")
    return X, y


@pytest.fixture
def cfg():
    c = load_config("configs/kick.yaml")
    c["cv"] = {**c["cv"], "n_splits": 3}
    c["grid"] = {"T": {"model": ["logreg", "dummy"]}}
    return c


@pytest.fixture
def no_cleaning(monkeypatch):
    """Hide modules/cleaning.py as if Thành's PR were not merged, whatever the branch holds."""
    real = pipeline_slots.optional_attr
    monkeypatch.setattr(pipeline_slots, "optional_attr",
                        lambda module, attr: None if module == "cleaning" else real(module, attr))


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


def test_fallback_refuses_non_default_value(cfg, no_cleaning):
    run_cfg = {**expand_grid("T", cfg)[0], "drop_sparse": True}
    with pytest.raises(ValueError, match="cleaning.py"):
        pipeline_slots.assemble(run_cfg)


def test_fallback_clean_drops_wheeltypeid_only(cfg, no_cleaning):
    X, y = kick_like()
    pipe, fallbacks = pipeline_slots.assemble(expand_grid("T", cfg)[0])
    out = pipe.named_steps["clean"].fit_transform(X)
    assert "WheelTypeID" not in out and out.shape[1] == X.shape[1] - 1
    assert (out["MMRAcquisitionAuctionAveragePrice"] == 0).any()  # fallback leaves disguised missing prices
    assert "clean" in fallbacks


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


def test_unknown_model_and_nan_rules(cfg):
    base = expand_grid("T", cfg)[0]
    with pytest.raises(ValueError, match="not in any MODELS"):
        pipeline_slots.assemble({**base, "model": "no_such_model"})
    with pytest.raises(ValueError, match="does not accept"):
        pipeline_slots.assemble({**base, "numeric_imputer": "none"})
    with pytest.raises(ValueError, match="PCA cannot take NaN"):
        pipeline_slots.assemble({**base, "model": "dummy", "numeric_imputer": "none", "pca_variance": 0.9})


def test_dense_model_gets_dense_matrix(cfg):
    X, y = kick_like()
    registry = {"gnb": {"make": GaussianNB, "dense": True, "nan_ok": False, "score": "proba"}}
    pipe, _ = pipeline_slots.assemble({**expand_grid("T", cfg)[0], "model": "gnb"}, registry)
    pipe.fit(X, y)  # GaussianNB raises TypeError on a sparse matrix
    assert pipe.predict_proba(X).shape == (len(X), 2)


def test_no_imputer_path_keeps_nan_in_a_dense_matrix(cfg):
    X, y = kick_like()
    registry = {"rf": {"make": lambda: RandomForestClassifier(n_estimators=20, random_state=0), "dense": False,
                       "nan_ok": True, "score": "proba"}}
    run_cfg = {**expand_grid("T", cfg)[0], "model": "rf", "numeric_imputer": "none", "scaler": "none"}
    pipe, _ = pipeline_slots.assemble(run_cfg, registry)
    pipe.fit(X, y)  # RandomForest raises on NaN inside a sparse matrix
    Xt = pipe[:-1].transform(X)
    assert not hasattr(Xt, "toarray") and np.isnan(Xt).any()


def test_svc_rbf_refuses_large_training_set(cfg, tmp_path):
    X, y = kick_like(n=200)
    cfg["grid"]["S"] = {"model": ["svc_rbf"]}
    entry = pipeline_slots.collect_models()["svc_rbf"]
    entry["max_rows"] = 100  # same check as the 20 000-row limit, on a small table
    try:
        with pytest.raises(ValueError, match="subsample"):
            run_batch("S", cfg, X, y, run_by="test", results_dir=tmp_path)
        cfg["grid"]["S"] = {"model": ["svc_rbf"], "subsample": [90]}
        df = run_batch("S", cfg, X, y, run_by="test", results_dir=tmp_path)
        assert df["n_rows"].tolist() == [90] and "subsample" in df["notes"][0]
    finally:
        entry["max_rows"] = 20_000


def test_refuses_whole_dataset(cfg, tmp_path):
    X, y = kick_like(n=72983)
    with pytest.raises(ValueError, match="training rows"):
        run_batch("T", cfg, X, y, run_by="test", results_dir=tmp_path)


def test_scalers_and_pca():
    assert make_scaler("none") == "passthrough" and make_scaler(None) == "passthrough"
    assert isinstance(make_scaler("standard"), StandardScaler)
    assert make_scaler({"minmax": [-1, 1]}).feature_range == (-1, 1)
    assert isinstance(make_scaler("minmax"), MinMaxScaler)
    with pytest.raises(ValueError):
        make_scaler({"minmax": [1, 0]})
    with pytest.raises(ValueError):
        make_scaler("robust")
    assert make_pca(None) == "passthrough" and make_pca(0.95).n_components == 0.95
    for bad in (0, 1, 1.5, True, "0.9"):
        with pytest.raises(ValueError):
            make_pca(bad)


def test_load_config_checks_keys(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks required keys"):
        load_config(bad)
    cfg = load_config("configs/kick.yaml")
    assert cfg["split"]["seed"] == 2026 and cfg["defaults"]["min_frequency"] == 10


def test_set_seed_is_reproducible():
    set_seed(7)
    a = np.random.rand(3)
    set_seed(7)
    assert np.allclose(a, np.random.rand(3))
