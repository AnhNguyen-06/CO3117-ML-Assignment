import inspect
import warnings
from typing import Any, Dict
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

def supports_mlp_sample_weight() -> bool:
    sig = inspect.signature(MLPClassifier.fit)
    return "sample_weight" in sig.parameters

def build_mlp (
        hidden_layer_size: tuple = (128, 64),
        alpha: float = 1e-4,
        learning_rate_init:  float = 1e-3,
        max_epoch: int = 200,
        early_stopping: bool = True,
        random_state: int = 42,
        **kawrgs: Any,
) -> MLPClassifier:
    if isinstance(hidden_layer_size, list):
        hidden_layer_size = tuple(hidden_layer_size)

    return MLPClassifier(
        hidden_layer_size = hidden_layer_size,
        alpha = alpha,
        learning_rate_init = learning_rate_init,
        max_epoch = max_epoch,
        early_stopping=early_stopping
        random_state=random_state,
        n_iter_no_change= 10,
        validation_fraction= 0.1,
        **kwargs,
    )


def get_mlp_fit_parameter(
    y : np.ndarray,
    balanced: bool = True,
    step_name: str = "model",

) -> Dict[str, np.ndarray]:

    if not balanced:
        return {}
    if not supports_mlp_sample_weight():
        warnings.warn(
            "The current scikit-learn version (< 1.7) does not support sample_weight in "
            "MLPClassifier.fit(). The MLP will be trained without class balancing (unweighted).",
            UserWarning,
        )
        return {}
    weights = compute_sample_weight(class_weight="balanced", y=y)
    return {f"{step_name}__sample_weight": weights}

MODELS = {
    "mlp": build_mlp,
}