"""QA-3.4: both registered classifiers work behind categorical preprocessing."""
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modules.encoding import make_encoder
from modules.models_knn_nb import MODELS


@pytest.mark.parametrize("name", ["knn", "gaussian_nb"])
def test_registered_model_pipeline(name):
    X = pd.DataFrame({"number": np.arange(40), "category": ["a", "b"] * 20})
    y = np.tile([0, 1], 20)
    entry = MODELS[name]
    encoder = make_encoder("onehot_min_frequency", sparse_output=not entry["dense"])
    prep = ColumnTransformer([("num", StandardScaler(), ["number"]),
                              ("cat", encoder, ["category"])],
                             sparse_threshold=0 if entry["dense"] else 1)
    pipe = make_pipeline(prep, entry["make"]())
    pipe.fit(X, y)
    assert pipe.predict_proba(X).shape == (40, 2)
    assert entry["score"] == "proba" and not entry["nan_ok"]
    if name == "gaussian_nb":
        assert isinstance(prep.transform(X), np.ndarray)
    else:
        assert pipe[-1].n_jobs == -1
