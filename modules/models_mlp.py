# modules/models_mlp.py
import inspect
import warnings
from typing import Any, Dict
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight


def supports_mlp_sample_weight() -> bool:
    """Check whether the installed scikit-learn version accepts sample_weight in fit()."""
    sig = inspect.signature(MLPClassifier.fit)
    return "sample_weight" in sig.parameters


def build_mlp(
    hidden_layer_sizes: tuple = (128, 64),
    alpha: float = 1e-4,
    learning_rate_init: float = 1e-3,
    max_iter: int = 200,
    early_stopping: bool = True,
    random_state: int = 42,
    **kwargs: Any,
) -> MLPClassifier:
    """Build an MLPClassifier for the traditional (scikit-learn) pipeline."""
    if isinstance(hidden_layer_sizes, list):
        hidden_layer_sizes = tuple(hidden_layer_sizes)
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=early_stopping,
        n_iter_no_change=10,
        validation_fraction=0.1,
        random_state=random_state,
        **kwargs,
    )


def get_mlp_fit_params(
    y: np.ndarray,
    balanced: bool = True,
    step_name: str = "model",
) -> Dict[str, np.ndarray]:
    """Generate fit_params containing class-balanced sample_weight to pass into a Pipeline."""
    if not balanced:
        return {}
    weights = compute_sample_weight(class_weight="balanced", y=y)
    if not supports_mlp_sample_weight():
        warnings.warn(
            "scikit-learn < 1.7 does not support sample_weight in "
            "MLPClassifier.fit(). The model will run unweighted.",
            UserWarning,
        )
        return {}

    return {f"{step_name}__sample_weight": weights}


MODELS = {
    "mlp": {
        "make": build_mlp,
        "dense": False,
        "nan_ok": False,
        "score": "proba",
        "fit_params": get_mlp_fit_params,
    }
    
}