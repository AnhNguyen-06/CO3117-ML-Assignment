from unittest.mock import patch
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modules.models_mlp import build_mlp, get_mlp_fit_params, supports_mlp_sample_weight


@pytest.mark.skipif(
    not supports_mlp_sample_weight(),
    reason="Installed scikit-learn does not support MLP sample_weight.",
)
def test_mlp_sample_weight_forwarding():
    
    X, y = make_classification(
        n_samples=200, n_features=8, weights=[0.88, 0.12], random_state=42
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", build_mlp(hidden_layer_sizes=(16,), max_iter=10, random_state=42)),
    ])
    fit_params = get_mlp_fit_params(y, balanced=True, step_name="model")

    captured_weights = []
    orig_fit = MLPClassifier.fit

    def mock_fit(self, X_in, y_in, *args, **kwargs):
        
        sw = kwargs.pop("sample_weight", None)
        captured_weights.append(sw)
        
        if supports_mlp_sample_weight() and sw is not None:
            kwargs["sample_weight"] = sw
        return orig_fit(self, X_in, y_in, *args, **kwargs)

    with patch.object(MLPClassifier, "fit", new=mock_fit):
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cross_validate(pipe, X, y, cv=cv, scoring="f1_macro", params=fit_params)

    
    assert len(captured_weights) == 3, "MLP fit cannot call enough 3 fold."
    for fold_w in captured_weights:
        assert fold_w is not None, "Pipeline cannot pass sample_weight to model."
        assert np.all(fold_w > 0), "sample_weight must be positive."
        assert len(np.unique(fold_w)) == 2, "sample_weight must have two class-specific values."