"""Pipeline slots, fallbacks, NaN and dense rules, scalers, PCA and config loading."""
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from modules import pipeline_slots
from modules.config import load_config, set_seed
from modules.experiment_runner import expand_grid
from modules.scaling_reduction import make_pca, make_scaler
from synthetic_kick import kick_like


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


def test_discrete_mask_marks_both_categorical_branches(cfg):
    """E9's mutual_info needs cat__ and cat_high__ columns as discrete, num__ as continuous."""
    X, y = kick_like()
    pipe, _ = pipeline_slots.assemble({**expand_grid("T", cfg)[0], "high_cardinality_cols": ["Model"]})
    pipe.fit(X, y)
    names = pipe.named_steps["prep"].get_feature_names_out()
    mask = pipeline_slots.discrete_mask(names)
    prefixes = {n.split("__")[0] for n in names}
    assert prefixes == {"num", "cat", "cat_high"}
    assert all(m == (not n.startswith("num__")) for n, m in zip(names, mask))
