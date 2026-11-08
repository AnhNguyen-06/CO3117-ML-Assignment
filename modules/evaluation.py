"""QA-3.1: test metrics, paired bootstrap and exact McNemar.

CV belongs to experiment_runner. Use final_eval on the real holdout only in W5;
W3 tests use synthetic data. Positive class is IsBadBuy=1.
"""
from pathlib import Path
from time import perf_counter
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "results"


def _vector(values):
    arr = np.asarray(values)
    return arr[:, 1] if arr.ndim == 2 and arr.shape[1] == 2 else arr.ravel()


def test_scores(y, y_pred, y_score=None):
    """Seven metrics; AUC/AP use continuous scores, never thresholded labels.

    AUC is NaN on one-class samples. Without scores both AUC and AP are NaN.
    """
    y, pred = np.asarray(y).ravel(), np.asarray(y_pred).ravel()
    result = {
        "f1_macro": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_kick": float(precision_score(y, pred, zero_division=0)),
        "recall_kick": float(recall_score(y, pred, zero_division=0)),
        "f1_kick": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float("nan"), "avg_precision": float("nan"),
    }
    if y_score is not None:
        scores = _vector(y_score)
        result["avg_precision"] = float(average_precision_score(y, scores))
        if np.unique(y).size == 2:
            result["roc_auc"] = float(roc_auc_score(y, scores))
    return result


test_scores.__test__ = False


def bootstrap_ci(y, y_pred, y_score=None, metric="f1_macro", n_bootstraps=1000,
                 alpha=0.05, random_state=42):
    """Paired row bootstrap percentile CI; skip one-class draws for ROC-AUC.

    Returns low/high and bootstrap mean. No refitting; all arrays use the same
    resampled indices. F1 always includes both classes.
    """
    if metric not in ("f1_macro", "roc_auc"):
        raise ValueError("metric must be f1_macro or roc_auc")
    y, pred = np.asarray(y).ravel(), np.asarray(y_pred).ravel()
    scores = None if y_score is None else _vector(y_score)
    if not len(y) or len(pred) != len(y) or (scores is not None and len(scores) != len(y)):
        raise ValueError("Nonempty, equal-length labels, predictions and scores required")
    if n_bootstraps < 1 or not 0 < alpha < 1:
        raise ValueError("n_bootstraps must be positive and alpha must be in (0, 1)")
    if metric == "roc_auc" and (scores is None or np.unique(y).size != 2):
        raise ValueError("ROC-AUC bootstrap requires scores and both classes")
    rng, values = np.random.default_rng(random_state), []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, len(y), size=len(y))
        if metric == "roc_auc":
            if np.unique(y[idx]).size < 2:
                continue
            values.append(roc_auc_score(y[idx], scores[idx]))
        else:
            values.append(f1_score(y[idx], pred[idx], labels=[0, 1], average="macro", zero_division=0))
    if not values:
        raise ValueError("No valid bootstrap draws; increase n_bootstraps")
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return {"low": float(low), "high": float(high), "mean": float(np.mean(values))}


def mcnemar(y, pred_a, pred_b):
    """Exact two-sided test; rows=A correct/wrong, columns=B correct/wrong."""
    y, a, b = np.asarray(y).ravel(), np.asarray(pred_a).ravel(), np.asarray(pred_b).ravel()
    if not len(y) or len(y) != len(a) or len(y) != len(b):
        raise ValueError("Nonempty, equal-length paired predictions required")
    a, b = a == y, b == y
    table = [[int((a & b).sum()), int((a & ~b).sum())],
             [int((~a & b).sum()), int((~a & ~b).sum())]]
    n01, n10 = table[0][1], table[1][0]
    pvalue = binomtest(n01, n01 + n10, p=0.5).pvalue if n01 + n10 else 1.0
    return {"table": table, "b": n01, "c": n10, "discordant": n01 + n10,
            "pvalue": float(pvalue)}


def _continuous_scores(pipe, X, score=None):
    """Use the requested MODELS score scale; None retains automatic detection."""
    if score not in (None, "proba", "decision"):
        raise ValueError("score must be None, proba or decision")
    if score is None:
        score = "proba" if hasattr(pipe, "predict_proba") else "decision"
    method = "predict_proba" if score == "proba" else "decision_function"
    if not hasattr(pipe, method):
        raise TypeError(f"Classifier does not provide requested score method {method}")
    if score == "proba":
        positive = np.flatnonzero(np.asarray(pipe.classes_) == 1)
        if len(positive) != 1:
            raise ValueError("Expected a classifier with positive class 1")
        return np.asarray(pipe.predict_proba(X))[:, positive[0]], "proba", 0.5
    if not np.array_equal(pipe.classes_, [0, 1]):
        raise ValueError("Binary decision scores require classes [0, 1]")
    return np.asarray(pipe.decision_function(X)).ravel(), "decision", 0.0


def _feature_count(pipe, X):
    if hasattr(pipe, "steps") and len(pipe.steps) > 1:
        sample = X.iloc[:1] if hasattr(X, "iloc") else X[:1]
        return int(pipe[:-1].transform(sample).shape[1])
    return int(pipe.n_features_in_)


def _threshold_metrics(y, pred, scores, suffix, auc_ci, n_bootstraps, random_state):
    result = {f"{key}_{suffix}": value for key, value in test_scores(y, pred, scores).items()}
    f1_ci = bootstrap_ci(y, pred, metric="f1_macro", n_bootstraps=n_bootstraps,
                         random_state=random_state)
    for metric, ci in (("f1_macro", f1_ci), ("roc_auc", auc_ci)):
        result.update({f"{metric}_{suffix}_ci_{bound}": ci[bound] for bound in ("low", "high")})
    return result


def final_eval(name, pipe, X_tr, y_tr, X_te, y_te, threshold, fit_params=None, *,
               score=None, results_dir=None, n_bootstraps=1000, random_state=42):
    """Fit on train, evaluate default/E10 thresholds, save two CSV snapshots.

    Returns one-row DataFrame. Metric suffixes: _default, _threshold; CI columns
    append _ci_low/_ci_high. Predictions: test_idx, y_true, score, pred_default,
    pred_threshold. Indexed X_te preserves official row IDs; arrays use positions.
    Re-running replaces this model's snapshots, not experiment grid CSVs.
    fit_time_s measures fit; predict_time_s measures one score call. threshold=None
    uses the default (e.g. Dummy). Pass score=MODELS[name]["score"] to use the
    same scale as E10; None retains automatic detection for existing callers.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("name must contain only letters, digits, underscores or hyphens")
    if np.unique(y_te).size != 2:
        raise ValueError("Final evaluation requires both classes in the holdout")
    start = perf_counter()
    pipe.fit(X_tr, y_tr, **(fit_params or {}))
    fit_time = perf_counter() - start
    start = perf_counter()
    scores, scale, default = _continuous_scores(pipe, X_te, score)
    predict_time = perf_counter() - start
    threshold = default if threshold is None else float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    pred_default, pred_threshold = (scores >= default).astype(int), (scores >= threshold).astype(int)
    row = {"model": name, "score_scale": scale, "threshold_default": default,
           "threshold": threshold, "n_train": len(y_tr), "n_test": len(y_te),
           "n_features": _feature_count(pipe, X_te), "fit_time_s": fit_time,
           "predict_time_s": predict_time}
    auc_ci = bootstrap_ci(y_te, pred_default, scores, "roc_auc", n_bootstraps=n_bootstraps,
                          random_state=random_state)
    for suffix, pred in (("default", pred_default), ("threshold", pred_threshold)):
        row.update(_threshold_metrics(y_te, pred, scores, suffix, auc_ci, n_bootstraps, random_state))
    result = pd.DataFrame([row])
    root = RESULTS_DIR if results_dir is None else Path(results_dir)
    (root / "E6").mkdir(parents=True, exist_ok=True)
    (root / "preds").mkdir(parents=True, exist_ok=True)
    indices = X_te.index.to_numpy() if hasattr(X_te, "index") else np.arange(len(y_te))
    predictions = pd.DataFrame({"test_idx": indices, "y_true": np.asarray(y_te), "score": scores,
                                "pred_default": pred_default, "pred_threshold": pred_threshold})
    result.to_csv(root / "E6" / f"{name}.csv", index=False)
    predictions.to_csv(root / "preds" / f"{name}.csv", index=False)
    return result
