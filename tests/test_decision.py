import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from modules.decision import best_threshold, oof_scores, write_e10_results


def test_best_threshold_is_not_worse_than_default():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.05, 0.20, 0.45, 0.52, 0.70, 0.95])

    result = best_threshold(y, scores, score_method="predict_proba")

    assert result["default_threshold"] == 0.5
    assert result["best_oof_f1_macro"] >= result["default_oof_f1_macro"]


def test_decision_function_uses_zero_scale_for_positive_scores():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.08, 0.12, 0.18, 0.25])

    result = best_threshold(y, scores, score_method="decision_function")

    assert result["default_threshold"] == 0.0
    assert abs(result["best_threshold"]) < 0.5


def test_oof_scores_returns_linear_svm_decision_function():
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=5,
        random_state=17,
    )
    pipe = make_pipeline(StandardScaler(), LinearSVC(random_state=17))

    scores, method = oof_scores(
        pipe,
        X,
        y,
        {"n_splits": 3, "seed": 17, "n_jobs": 1},
    )

    assert method == "decision_function"
    assert scores.shape == (len(y),)
    assert np.isfinite(scores).all()


def test_oof_scores_returns_positive_class_probability():
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=5,
        random_state=23,
    )
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    scores, method = oof_scores(
        pipe,
        X,
        y,
        {"n_splits": 3, "seed": 23, "n_jobs": 1},
    )

    assert method == "predict_proba"
    assert scores.shape == (len(y),)
    assert np.all((scores >= 0) & (scores <= 1))


def test_write_e10_results_persists_metadata_and_oof_rows(tmp_path):
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.3, 0.7, 0.9])

    path = write_e10_results(
        "demo",
        y,
        scores,
        "predict_proba",
        results_dir=tmp_path,
    )

    saved = pd.read_csv(path)
    assert len(saved) == len(y)
    assert saved["model"].eq("demo").all()
    assert saved["score_method"].eq("predict_proba").all()
    np.testing.assert_array_equal(saved["y_true"].to_numpy(), y)
    np.testing.assert_allclose(saved["oof_score"].to_numpy(), scores)
    assert saved["best_oof_f1_macro"].iloc[0] >= saved["default_oof_f1_macro"].iloc[0]
