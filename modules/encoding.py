"""QA-3.3: categorical encoders fitted inside each training fold."""
import numpy as np
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder


def make_encoder(name, **params):
    """Build an encoder; tuning parameters cannot change unknown-value policy.

    TargetEncoder.fit_transform cross-fits internally. Do not substitute
    fit(...).transform(...) on training data. Missing categories normally pass
    through the runner's imputer; ordinal_nan deliberately preserves NaN.
    """
    if name == "onehot_min_frequency":
        return OneHotEncoder(**{"min_frequency": 10, **params,
                                "handle_unknown": "infrequent_if_exist"})
    if name == "ordinal":
        return OrdinalEncoder(**{**params, "handle_unknown": "use_encoded_value", "unknown_value": -1})
    if name == "ordinal_nan":
        return OrdinalEncoder(**{**params, "handle_unknown": "use_encoded_value",
                                 "unknown_value": np.nan, "encoded_missing_value": np.nan})
    if name == "target":
        return TargetEncoder(**{"target_type": "binary", "random_state": 42, **params})
    raise ValueError(f"Unknown encoder {name!r}; use onehot_min_frequency, ordinal, target or ordinal_nan")
