"""QA-3.3: unknown/missing levels, v0 equivalence and cross-fitting."""
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder

from modules.encoding import make_encoder
from modules.data_download import DATA_DIR, holdout_split, load_kick


def ordered_frame(values):
    return pd.DataFrame({"Model": pd.Categorical(values, ordered=True)})


def test_onehot_matches_runner_v0_and_unseen_levels():
    train = ordered_frame(["common"] * 20 + ["rare"] * 2)
    validation = ordered_frame(["common", "rare", "unseen"])
    encoder = make_encoder("onehot_min_frequency")
    reference = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)
    np.testing.assert_array_equal(encoder.fit_transform(train).toarray(),
                                  reference.fit_transform(train).toarray())
    np.testing.assert_array_equal(encoder.transform(validation).toarray(),
                                  reference.transform(validation).toarray())
    assert np.array_equal(encoder.transform(validation).toarray()[1],
                          encoder.transform(validation).toarray()[2])


def test_ordinal_unknown_and_nan_policy():
    train = ordered_frame(["a", "b", None])
    validation = ordered_frame(["a", "new", None])
    ordinal = make_encoder("ordinal").fit(train)
    assert ordinal.transform(validation)[1, 0] == -1
    nan_encoder = make_encoder("ordinal_nan").fit(train)
    assert np.isnan(nan_encoder.transform(validation)[1:, 0]).all()


def test_target_encoder_cross_fits_training_rows():
    X = ordered_frame([f"unique{i}" for i in range(100)])
    y = np.tile([0, 1], 50)
    encoder = make_encoder("target", smooth=0)
    cross_fitted = encoder.fit_transform(X, y)
    memorized = encoder.transform(X)
    np.testing.assert_allclose(cross_fitted, 0.5)
    np.testing.assert_allclose(memorized.ravel(), y)
    np.testing.assert_allclose(encoder.transform(ordered_frame(["unseen"])), 0.5)


def test_encoder_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown encoder"):
        make_encoder("unsupported")


@pytest.mark.skipif(not (DATA_DIR / "dataset_41162.pq").exists(), reason="Kick not downloaded")
@pytest.mark.parametrize("name", ["onehot_min_frequency", "ordinal", "target", "ordinal_nan"])
def test_encoder_on_real_ordered_kick_train(name):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    X, y = load_kick(DATA_DIR / "dataset_41162.pq")
    train_idx, _ = holdout_split(y)
    sample_idx = train_idx[:3000]
    categories = X.iloc[sample_idx].select_dtypes(include=["category", "object"])
    assert any(dtype.ordered for dtype in categories.dtypes if isinstance(dtype, pd.CategoricalDtype))
    pipeline = make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"), make_encoder(name))
    encoded = pipeline.fit_transform(categories, y.iloc[sample_idx])
    transformed = pipeline.transform(categories.iloc[:50])
    values = encoded.toarray() if hasattr(encoded, "toarray") else encoded
    assert values.shape[0] == 3000 and transformed.shape[1] == values.shape[1]
    assert np.isfinite(values).all()
