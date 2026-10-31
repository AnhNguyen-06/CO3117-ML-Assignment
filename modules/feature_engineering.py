"""QA-3.5: fold-local price, group and usage features for Kick.

Groups: price_ratios (ratios and differences), group_stats, usage. Group std uses
ddof=1; a zero std produces z=0 for observed values. Missing input stays missing.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

GROUPS = ("price_ratios", "group_stats", "usage")
ACQUISITION = "MMRAcquisitionAuctionAveragePrice"
RETAIL = "MMRAcquisitionRetailAveragePrice"
MMR_PAIRS = (
    ("MMRCurrentAuctionAveragePrice", ACQUISITION),
    ("MMRCurrentAuctionCleanPrice", "MMRAcquisitionAuctionCleanPrice"),
    ("MMRCurrentRetailAveragePrice", RETAIL),
    ("MMRCurrentRetailCleanPrice", "MMRAcquisitonRetailCleanPrice"),
)
GROUP_VALUES = ("VehBCost", "VehOdo")


def _number(X, column, price=False):
    values = pd.to_numeric(X[column], errors="coerce").astype(float)
    return values.where(values > 1) if price else values


def _price_features(X):
    cost = _number(X, "VehBCost", price=True)
    out = {
        "fe_cost_auction_ratio": cost / _number(X, ACQUISITION, price=True),
        "fe_cost_retail_diff": cost - _number(X, RETAIL, price=True),
        "fe_warranty_cost_ratio": _number(X, "WarrantyCost") / cost,
    }
    for current, acquisition in MMR_PAIRS:
        out[f"fe_{current}_diff"] = _number(X, current, price=True) - _number(X, acquisition, price=True)
    return out


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Preserve original columns/index and append float features.

    Model with fewer than min_group_size training rows falls back to Make, then
    global training statistics. Make uses the same minimum size. Missing/unseen
    keys follow the same fallback. No labels or transform-time rows are learned.
    """

    def __init__(self, groups=None, min_group_size=30):
        self.groups = groups
        self.min_group_size = min_group_size

    def _check_frame(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureBuilder requires a pandas DataFrame")
        if X.columns.has_duplicates:
            raise ValueError("FeatureBuilder requires unique column names")

    def _required_columns(self):
        required = set()
        if "price_ratios" in self.groups_:
            required.update(["VehBCost", "WarrantyCost", ACQUISITION, RETAIL])
            required.update(c for pair in MMR_PAIRS for c in pair)
        if "group_stats" in self.groups_:
            required.update(["Model", "Make", *GROUP_VALUES])
        if "usage" in self.groups_:
            required.update(["VehOdo", "VehicleAge"])
        return required

    def fit(self, X, y=None):
        self._check_frame(X)
        self.groups_ = tuple(GROUPS if self.groups is None else self.groups)
        if set(self.groups_) - set(GROUPS):
            raise ValueError(f"groups must be chosen from {GROUPS}")
        if self.min_group_size < 1:
            raise ValueError("min_group_size must be positive")
        missing = self._required_columns() - set(X.columns)
        if missing:
            raise ValueError(f"Missing columns for FeatureBuilder: {sorted(missing)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.group_stats_, self.global_stats_ = {}, {}
        if "group_stats" in self.groups_:
            self._fit_groups(X)
        self.output_features_ = list(self._new_features(X))
        if set(self.output_features_) & set(X.columns):
            raise ValueError("Engineered feature names collide with input columns")
        return self

    def _fit_groups(self, X):
        for column in GROUP_VALUES:
            values = _number(X, column, price=column == "VehBCost")
            self.global_stats_[column] = (values.mean(), values.std(ddof=1))
            for key in ("Model", "Make"):
                frame = pd.DataFrame({"key": X[key].astype(object), "value": values})
                grouped = frame.groupby("key", observed=True, dropna=True)["value"]
                stats = grouped.agg(["mean", "std", "size"])
                self.group_stats_[key, column] = stats.loc[stats["size"] >= self.min_group_size]

    def _group_features(self, X):
        out = {}
        for column in GROUP_VALUES:
            global_mean, global_std = self.global_stats_[column]
            means, stds = [], []
            for key in ("Model", "Make"):
                stats = self.group_stats_[key, column]
                keys = X[key].astype(object)
                means.append(keys.map(stats["mean"]).astype(float))
                stds.append(keys.map(stats["std"]).astype(float))
            mean = means[0].fillna(means[1]).fillna(global_mean)
            std = stds[0].fillna(stds[1]).fillna(global_std)
            values = _number(X, column, price=column == "VehBCost")
            z = (values - mean) / std.replace(0, np.nan)
            z = z.mask(std.eq(0) & values.notna() & mean.notna(), 0.0)
            out.update({f"fe_{column}_group_mean": mean, f"fe_{column}_group_std": std,
                        f"fe_{column}_group_z": z})
        return out

    def _new_features(self, X):
        out = {}
        if "price_ratios" in self.groups_:
            out.update(_price_features(X))
        if "group_stats" in self.groups_:
            out.update(self._group_features(X))
        if "usage" in self.groups_:
            out["fe_odo_per_year"] = _number(X, "VehOdo") / _number(X, "VehicleAge").clip(lower=1)
        return out

    def transform(self, X):
        check_is_fitted(self, "output_features_")
        self._check_frame(X)
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Input columns/order must match those seen during fit")
        out = X.copy()
        for name, values in self._new_features(X).items():
            out[name] = values.replace([np.inf, -np.inf], np.nan).astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_features_")
        return np.asarray([*self.feature_names_in_, *self.output_features_], dtype=object)
