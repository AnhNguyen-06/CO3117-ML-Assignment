# modules/decision.py
import inspect
from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def _detect_scoring_method(estimator: Any) -> str:
    """Determine the model's scoring method: 'predict_proba' or 'decision_function'."""
    final_est = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if hasattr(final_est, "predict_proba"):
        return "predict_proba"
    if hasattr(final_est, "decision_function"):
        return "decision_function"
    raise AttributeError(
        f"Model {type(final_est).__name__} has neither predict_proba nor decision_function."
    )


def oof_scores(
    pipe: Any,
    X: Any,
    y: np.ndarray,
    cv_cfg: Dict[str, Any],
    fit_params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, str]:
    """
    Get out-of-fold (OOF) prediction scores on the training set via cross_val_predict.
    Pass fit_params through the `params` argument so the MLP is class-balanced with
    sample_weight, exactly as during CV.
    """
    n_splits = int(cv_cfg.get("n_splits", 5))
    seed = int(cv_cfg.get("seed", cv_cfg.get("random_state", 42)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    method = _detect_scoring_method(pipe)
    cvp_sig = inspect.signature(cross_val_predict)
    kwargs: Dict[str, Any] = {"cv": cv, "method": method, "n_jobs": cv_cfg.get("n_jobs", None)}

    if fit_params:
        if "params" in cvp_sig.parameters:
            kwargs["params"] = fit_params
        else:
            kwargs["fit_params"] = fit_params

    raw_scores = cross_val_predict(pipe, X, y, **kwargs)
    if method == "predict_proba" and raw_scores.ndim == 2:
        scores_1d = np.asarray(raw_scores[:, 1], dtype=np.float64)
    else:
        scores_1d = np.asarray(raw_scores, dtype=np.float64).ravel()

    return scores_1d, method


def best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_grid: int = 200,
) -> Dict[str, float]:
    """Find the threshold that maximizes macro-F1 on out-of-fold (OOF) scores."""
    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    s_arr = np.asarray(scores, dtype=np.float64).ravel()
    if len(y_arr) != len(s_arr):
        raise ValueError("y_true and scores must have the same length.")

    quantiles = np.linspace(0.01, 0.99, n_grid)
    candidates = np.unique(np.quantile(s_arr, quantiles))
    default_th = 0.5 if (s_arr.min() >= 0.0 and s_arr.max() <= 1.0) else 0.0
    candidates = np.unique(np.append(candidates, default_th))

    best_th = float(default_th)
    best_f1 = -1.0
    default_preds = (s_arr >= default_th).astype(np.int64)
    default_f1 = float(f1_score(y_arr, default_preds, average="macro", zero_division=0))

    for th in candidates:
        preds = (s_arr >= th).astype(np.int64)
        score = float(f1_score(y_arr, preds, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = float(th)

    return {
        "best_threshold": round(best_th, 6),
        "best_oof_f1_macro": round(best_f1, 5),
        "default_threshold": float(default_th),
        "default_oof_f1_macro": round(default_f1, 5),
    }