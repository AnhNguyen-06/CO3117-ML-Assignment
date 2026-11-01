"""Scaler and PCA choices for the numeric branch (E3, E4).

Both sit inside the numeric branch of the ColumnTransformer, never after it: one-hot output is sparse, which
MinMaxScaler refuses and StandardScaler cannot centre (plan §5.3).
"""
from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def make_scaler(spec):
    """`none` or None -> passthrough; `standard`; `minmax` or {minmax: [a, b]} -> MinMaxScaler((a, b))."""
    if spec is None or spec == "none":
        return "passthrough"
    if spec == "standard":
        return StandardScaler()
    if spec == "minmax":
        return MinMaxScaler()
    if isinstance(spec, dict) and set(spec) == {"minmax"}:
        low, high = spec["minmax"]
        if not low < high:
            raise ValueError(f"minmax range must have low < high, got {spec['minmax']}")
        return MinMaxScaler(feature_range=(low, high))
    raise ValueError(f"Unknown scaler {spec!r}; use none, standard, minmax or {{minmax: [a, b]}}")


def make_pca(variance):
    """None -> passthrough; a fraction in (0, 1) -> PCA keeping that share of the variance."""
    if variance is None:
        return "passthrough"
    if isinstance(variance, bool) or not isinstance(variance, (int, float)) or not 0 < variance < 1:
        raise ValueError(f"pca_variance must be null or a number in (0, 1), got {variance!r}")
    return PCA(n_components=variance, svd_solver="full")
