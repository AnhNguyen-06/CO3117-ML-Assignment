"""QA-3.5: numerical features and train-only group fallback statistics."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from modules.feature_engineering import FeatureBuilder, MMR_PAIRS


def cars():
    frame = pd.DataFrame({
        "Model": pd.Categorical(["large"] * 30 + ["small"] * 5 + ["other"] * 5, ordered=True),
        "Make": pd.Categorical(["A"] * 35 + ["B"] * 5, ordered=True),
        "VehBCost": np.arange(100, 140, dtype=float),
        "VehOdo": np.arange(1000, 1040, dtype=float),
        "VehicleAge": [0, 1, 2, 3] * 10,
        "WarrantyCost": np.full(40, 10.0),
    }, index=np.arange(200, 240))
    for current, acquisition in MMR_PAIRS:
        frame[acquisition] = 80.0
        frame[current] = 90.0
    return frame


def test_price_features_guard_invalid_prices_and_preserve_input():
    X = cars()
    X.loc[200:202, "MMRAcquisitionAuctionAveragePrice"] = [0, 1, -1]
    X.loc[203, "VehBCost"] = 1
    original = X.copy(deep=True)
    out = FeatureBuilder(groups=["price_ratios", "usage"]).fit_transform(X)
    pd.testing.assert_frame_equal(X, original)
    pd.testing.assert_frame_equal(out[X.columns], X)
    assert out.loc[200:202, "fe_cost_auction_ratio"].isna().all()
    assert np.isnan(out.loc[203, "fe_warranty_cost_ratio"])
    assert out.loc[204, "fe_cost_auction_ratio"] == 104 / 80
    assert out.loc[204, "fe_cost_retail_diff"] == 24
    assert out.loc[204, "fe_MMRCurrentRetailAveragePrice_diff"] == 10
    assert out.loc[200, "fe_odo_per_year"] == 1000
    assert out.loc[202, "fe_odo_per_year"] == 1002 / 2
    assert not np.isinf(out.select_dtypes("number").to_numpy()).any()


def test_model_make_global_fallback_and_no_transform_learning():
    train = cars()
    builder = FeatureBuilder(groups=["group_stats"]).fit(train)
    heldout = train.iloc[[0, 30, 35, 39]].copy()
    heldout["Model"] = ["large", "small", "unseen", None]
    heldout["Make"] = ["A", "A", "B", None]
    out = builder.transform(heldout)
    model_values = train.iloc[:30]["VehBCost"]
    make_values = train.iloc[:35]["VehBCost"]
    expected = [model_values.mean(), make_values.mean(), train.VehBCost.mean(), train.VehBCost.mean()]
    np.testing.assert_allclose(out.fe_VehBCost_group_mean, expected)
    assert out.iloc[0].fe_VehBCost_group_std == pytest.approx(model_values.std(ddof=1))
    assert out.iloc[0].fe_VehBCost_group_z == pytest.approx(
        (heldout.iloc[0].VehBCost - model_values.mean()) / model_values.std(ddof=1))
    changed = heldout.copy()
    changed["VehBCost"] = 1e9
    changed["VehOdo"] = 1e9
    after = builder.transform(changed)
    pd.testing.assert_frame_equal(out.filter(regex="group_(mean|std)$"),
                                  after.filter(regex="group_(mean|std)$"))
    pd.testing.assert_frame_equal(out, builder.transform(heldout))


def test_zero_variance_and_missing_values():
    X = cars()
    X["VehBCost"] = 100.0
    X["VehOdo"] = 1000.0
    builder = FeatureBuilder(groups=["group_stats"]).fit(X)
    X.loc[200, "VehBCost"] = np.nan
    out = builder.transform(X)
    assert np.isnan(out.loc[200, "fe_VehBCost_group_z"])
    assert (out.loc[201:, "fe_VehBCost_group_z"] == 0).all()


def test_clone_pipeline_cv_and_numeric_column_discovery():
    X = cars()
    builder = FeatureBuilder(groups=["group_stats", "usage"], min_group_size=5)
    assert clone(builder).groups == builder.groups
    prep = ColumnTransformer([("num", SimpleImputer(), make_column_selector(dtype_include="number"))])
    pipe = make_pipeline(builder, prep, LogisticRegression(max_iter=1000))
    scores = cross_val_score(pipe, X, np.tile([0, 1], 20),
                             cv=StratifiedKFold(2, shuffle=True, random_state=42))
    assert np.isfinite(scores).all()
    pipe.fit(X, np.tile([0, 1], 20))
    out = pipe[0].transform(X)
    assert pipe[1].transform(out).shape[1] == X.select_dtypes("number").shape[1] + 7
    assert list(builder.get_feature_names_out()) == list(out.columns)


def test_empty_groups_is_passthrough():
    X = cars()
    pd.testing.assert_frame_equal(FeatureBuilder(groups=[]).fit_transform(X), X)
