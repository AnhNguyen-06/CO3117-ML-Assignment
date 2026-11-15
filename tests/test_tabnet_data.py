import json

import numpy as np
import pandas as pd

from modules.tabnet_data import TabNetPreprocessor
from modules.tabnet_split import split_kick_indices


def test_preprocessor_fits_numeric_statistics_and_vocab_from_train_only():
    train = pd.DataFrame({
        "VehOdo": [10.0, np.nan, 30.0],
        "Make": ["A", "A", None],
    })
    validation = pd.DataFrame({
        "VehOdo": [1000.0],
        "Make": ["VALIDATION_ONLY"],
    })

    preprocessor = TabNetPreprocessor(min_cat_freq=2)
    preprocessor.fit(train)
    preprocessor.transform(validation)

    assert preprocessor.imputer.statistics_[0] == 20.0
    assert "VALIDATION_ONLY" not in preprocessor.cat_vocab["Make"]


def test_missing_category_has_own_index_and_unknown_category_maps_to_zero():
    train = pd.DataFrame({
        "VehOdo": [10.0, 20.0, 30.0],
        "Make": ["A", "A", None],
    })
    validation = pd.DataFrame({
        "VehOdo": [40.0, 50.0],
        "Make": [None, "NEVER_SEEN"],
    })

    preprocessor = TabNetPreprocessor(min_cat_freq=2)
    preprocessor.fit(train)
    transformed = preprocessor.transform(validation)

    cat_idx = preprocessor.cat_idxs[0]
    missing_idx = preprocessor.cat_vocab["Make"]["__MISSING__"]
    assert transformed[0, cat_idx] == missing_idx
    assert transformed[1, cat_idx] == 0


def test_train_validation_test_indices_are_disjoint(tmp_path):
    n_rows = 30
    y = np.tile([0, 1], n_rows // 2)
    test_idx = list(range(10))
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({
            "n_rows": n_rows,
            "n_test": len(test_idx),
            "n_test_positive": int(y[test_idx].sum()),
            "test_idx": test_idx,
        }),
        encoding="utf-8",
    )

    train_idx, val_idx, test_idx, _ = split_kick_indices(
        y,
        split_json_path=split_path,
        val_size=0.20,
        seed=42,
    )

    train_set, val_set, test_set = map(set, (train_idx, val_idx, test_idx))
    assert not train_set & val_set
    assert not train_set & test_set
    assert not val_set & test_set
    assert train_set | val_set | test_set == set(range(n_rows))
