# modules/decision.py
import inspect
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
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
    *,
    score_method: Optional[str] = None,
) -> Dict[str, float]:
    """Find the macro-F1 threshold; specify the score method to set its default correctly."""
    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    s_arr = np.asarray(scores, dtype=np.float64).ravel()
    if len(y_arr) != len(s_arr):
        raise ValueError("y_true and scores must have the same length.")
    if not len(y_arr):
        raise ValueError("y_true and scores must be nonempty.")
    if not np.isfinite(s_arr).all():
        raise ValueError("scores must contain only finite values.")
    if n_grid < 2:
        raise ValueError("n_grid must be at least 2.")

    if score_method == "predict_proba":
        default_th = 0.5
    elif score_method == "decision_function":
        default_th = 0.0
    elif score_method is None:
        # Backwards-compatible fallback. E10 callers should pass score_method.
        default_th = 0.5 if (s_arr.min() >= 0.0 and s_arr.max() <= 1.0) else 0.0
    else:
        raise ValueError("score_method must be predict_proba, decision_function, or None.")

    quantiles = np.linspace(0.01, 0.99, n_grid)
    candidates = np.unique(np.quantile(s_arr, quantiles))
    # Include both default and all-negative boundaries among possible decisions.
    candidates = np.unique(np.append(candidates, [default_th, np.nextafter(s_arr.max(), np.inf)]))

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


def write_e10_results(
    model_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    score_method: str,
    results_dir: str | Path = "reports/results/E10",
) -> Path:
    """Write model metadata, selected threshold and every OOF score/label to CSV."""
    if not model_name or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                             for char in model_name):
        raise ValueError("model_name may contain only letters, digits, underscores and hyphens.")
    if score_method not in ("predict_proba", "decision_function"):
        raise ValueError("score_method must be predict_proba or decision_function.")

    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    if len(y_arr) != len(score_arr) or not len(y_arr):
        raise ValueError("y_true and scores must be nonempty and have the same length.")
    if not set(np.unique(y_arr)) <= {0, 1}:
        raise ValueError("E10 expects binary labels encoded as 0 and 1.")
    if not np.isfinite(score_arr).all():
        raise ValueError("scores must contain only finite values.")
    if score_method == "predict_proba" and (score_arr.min() < 0 or score_arr.max() > 1):
        raise ValueError("predict_proba scores must be between 0 and 1.")

    threshold_info = best_threshold(y_arr, score_arr, score_method=score_method)
    default_pred = (score_arr >= threshold_info["default_threshold"]).astype(np.int64)
    selected_pred = (score_arr >= threshold_info["best_threshold"]).astype(np.int64)
    frame = pd.DataFrame({
        "model": model_name,
        "score_method": score_method,
        "oof_idx": np.arange(len(y_arr)),
        "y_true": y_arr,
        "oof_score": score_arr,
        "default_threshold": threshold_info["default_threshold"],
        "best_threshold": threshold_info["best_threshold"],
        "default_oof_f1_macro": threshold_info["default_oof_f1_macro"],
        "best_oof_f1_macro": threshold_info["best_oof_f1_macro"],
        "pred_default": default_pred,
        "pred_selected": selected_pred,
    })

    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}.csv"
    frame.to_csv(output_path, index=False)
    return output_path
