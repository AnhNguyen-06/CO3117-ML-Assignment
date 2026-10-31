"""QA-3.1: numerical checks and final evaluation on synthetic holdouts only."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from modules.evaluation import bootstrap_ci, final_eval, mcnemar, test_scores


def test_hand_calculated_metrics():
    y = [1, 1, 0, 0]
    result = test_scores(y, [1, 0, 1, 0], [0.9, 0.4, 0.7, 0.1])
    assert result == pytest.approx({
        "f1_macro": 0.5, "accuracy": 0.5, "precision_kick": 0.5,
        "recall_kick": 0.5, "f1_kick": 0.5, "roc_auc": 0.75,
        "avg_precision": 5 / 6,
    })
    assert np.isnan(test_scores(y, y)["roc_auc"])


@pytest.mark.parametrize("metric", ["f1_macro", "roc_auc"])
def test_bootstrap_reproducible_interval(metric):
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 100)
    scores = y + rng.normal(0, 0.7, len(y))
    pred = (scores >= 0.5).astype(int)
    ci = bootstrap_ci(y, pred, scores, metric=metric)
    assert ci == bootstrap_ci(y, pred, scores, metric=metric)
    assert 0 <= ci["low"] <= test_scores(y, pred, scores)[metric] <= ci["high"] <= 1


def test_bootstrap_matches_paired_percentile_calculation():
    y, pred = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    rng = np.random.default_rng(17)
    values = []
    for _ in range(40):
        idx = rng.integers(0, len(y), size=len(y))
        values.append(test_scores(y[idx], pred[idx])["f1_macro"])
    ci = bootstrap_ci(y, pred, n_bootstraps=40, random_state=17)
    assert [ci["low"], ci["high"]] == pytest.approx(np.quantile(values, [0.025, 0.975]))


def test_bootstrap_rejects_missing_auc_scores():
    with pytest.raises(ValueError, match="scores and both classes"):
        bootstrap_ci([0, 1], [0, 1], metric="roc_auc")


def test_mcnemar_known_table():
    y = np.zeros(10, dtype=int)
    # Both correct=3; A only=5; B only=1; both wrong=1.
    a = [0] * 8 + [1, 1]
    b = [0] * 3 + [1] * 5 + [0, 1]
    result = mcnemar(y, a, b)
    assert result["table"] == [[3, 5], [1, 1]]
    assert result["discordant"] == 6
    assert result["pvalue"] == pytest.approx(0.21875)
    assert mcnemar(y, a, a)["pvalue"] == 1.0


@pytest.mark.parametrize("estimator,default,scale", [
    (LogisticRegression(random_state=42), 0.5, "proba"),
    (LinearSVC(random_state=42), 0.0, "decision"),
])
def test_final_eval_files_thresholds_and_fit_params(tmp_path, estimator, default, scale):
    X, y = make_classification(n_samples=180, n_features=6, random_state=8)
    X = pd.DataFrame(X, index=np.arange(1000, 1180))
    pipe = make_pipeline(StandardScaler(), estimator)
    step = pipe.steps[-1][0]
    weights = np.linspace(0.5, 2, 120)
    result = final_eval("synthetic", pipe, X.iloc[:120], y[:120], X.iloc[120:], y[120:],
                        0.25, {f"{step}__sample_weight": weights},
                        results_dir=tmp_path, n_bootstraps=40)
    stored = pd.read_csv(tmp_path / "E6/synthetic.csv")
    pred = pd.read_csv(tmp_path / "preds/synthetic.csv")
    pd.testing.assert_frame_equal(result, stored, check_dtype=False)
    assert pred["test_idx"].tolist() == X.index[120:].tolist()
    assert pred["y_true"].tolist() == y[120:].tolist()
    assert stored.loc[0, "threshold_default"] == default
    assert stored.loc[0, "score_scale"] == scale
    assert stored.loc[0, "n_features"] == 6
    assert stored.loc[0, "fit_time_s"] >= 0 and stored.loc[0, "predict_time_s"] >= 0
    expected = (pipe.predict_proba(X.iloc[120:])[:, 1] if scale == "proba"
                else pipe.decision_function(X.iloc[120:]))
    np.testing.assert_allclose(pred["score"], expected)
    np.testing.assert_array_equal(pred["pred_default"], expected >= default)
    np.testing.assert_array_equal(pred["pred_threshold"], expected >= 0.25)
    reference = make_pipeline(StandardScaler(), estimator.__class__(random_state=42))
    reference.fit(X.iloc[:120], y[:120], **{f"{step}__sample_weight": weights})
    np.testing.assert_allclose(pipe[-1].coef_, reference[-1].coef_)
    for suffix in ("default", "threshold"):
        measured = test_scores(y[120:], pred[f"pred_{suffix}"], expected)
        for key, value in measured.items():
            assert stored.loc[0, f"{key}_{suffix}"] == pytest.approx(value)
        assert f"roc_auc_{suffix}_ci_low" in stored


def test_final_eval_default_threshold_for_dummy(tmp_path):
    from sklearn.dummy import DummyClassifier
    X, y = np.arange(40).reshape(20, 2), np.tile([0, 1], 10)
    result = final_eval("dummy", DummyClassifier(), X[:10], y[:10], X[10:], y[10:],
                        None, results_dir=tmp_path, n_bootstraps=20)
    assert result.loc[0, "threshold"] == 0.5
    assert result.loc[0, "f1_macro_default"] == result.loc[0, "f1_macro_threshold"]
