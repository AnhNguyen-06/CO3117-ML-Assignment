"""Build the sklearn Pipeline for one run config, slot by slot (used by experiment_runner).

Order: clean -> FeatureBuilder -> ColumnTransformer [numeric: imputer -> scaler -> PCA; categorical: imputer ->
encoder, high-cardinality columns with their own encoder] -> feature selection -> model.
Each slot imports its owner's function. While that module is not on the branch being run, a slot whose config
value equals the v0 default falls back to plain scikit-learn and the slot name goes into the CSV `notes`; any other
value raises, because the fallback cannot honour it. Table of slots and fallbacks: docs/huong-dan/README.md.
"""
from __future__ import annotations

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from modules.model_registry import collect_models, model_entry, optional_attr
from modules.scaling_reduction import make_pca, make_scaler

__all__ = ["DISCRETE_PREFIXES", "assemble", "collect_models", "discrete_mask", "model_entry", "optional_attr"]


def _drop_wheeltypeid(X):
    """Fallback cleaning: WheelTypeID duplicates WheelType. MMR prices <= 1 stay as they are."""
    return X.drop(columns=["WheelTypeID"], errors="ignore")


class CategoricalColumns:
    """Column selector: category/object columns inside (high=True) or outside the high-cardinality list."""

    def __init__(self, high_cardinality_cols, high: bool):
        self.high_cardinality_cols = tuple(high_cardinality_cols)
        self.high = high

    def __call__(self, X):
        cats = X.select_dtypes(include=["category", "object"]).columns
        return [c for c in cats if (c in self.high_cardinality_cols) == self.high]


# Output names of the ColumnTransformer are "<branch>__<column>": num__, cat__ (low-cardinality categoricals) and
# cat_high__ (high_cardinality_cols). E9 treats cat__ and cat_high__ columns as discrete; with encoder "target" a
# branch outputs continuous means, so E9 on defaults v0 (one-hot in both branches) is where the mask is exact.
DISCRETE_PREFIXES = ("cat__", "cat_high__")


def discrete_mask(columns) -> list[bool]:
    """True for each output column of the categorical branches (for mutual_info_classif's discrete_features)."""
    return [str(c).startswith(DISCRETE_PREFIXES) for c in columns]


def _slot(owner_fn, value, default, fallback, slot: str, fallbacks: list, needs: str):
    """Use the owner's builder if present; otherwise the fallback, allowed only for the v0 default value."""
    if owner_fn is not None:
        return owner_fn()
    if value != default:
        raise ValueError(f"{slot}={value!r} needs {needs}, which is not on this branch; only {default!r} has a fallback")
    fallbacks.append(slot)
    return fallback()


def _encoder(name, run_cfg, dense, fallbacks, slot):
    make_encoder = optional_attr("encoding", "make_encoder")
    params = {"min_frequency": run_cfg["min_frequency"]} if name == "onehot_min_frequency" else {}
    enc = _slot(make_encoder and (lambda: make_encoder(name, **params)), name, "onehot_min_frequency",
                lambda: OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=run_cfg["min_frequency"]),
                slot, fallbacks, "modules/encoding.py")
    if dense and "sparse_output" in enc.get_params():
        enc.set_params(sparse_output=False)
    return enc


def _clean_step(run_cfg: dict, fallbacks: list[str]):
    clean = optional_attr("cleaning", "clean")
    if clean is not None:
        return FunctionTransformer(clean, kw_args={"zero_price_as_missing": run_cfg["zero_price_as_missing"],
                                                   "drop_sparse": run_cfg["drop_sparse"]})
    if run_cfg["drop_sparse"]:
        raise ValueError("drop_sparse: true needs modules/cleaning.py, which is not on this branch")
    fallbacks.append("clean")
    return FunctionTransformer(_drop_wheeltypeid)


def _feature_step(run_cfg: dict, fallbacks: list[str]):
    groups = run_cfg["engineered_features"]
    if not groups:
        return "passthrough"
    builder = optional_attr("feature_engineering", "FeatureBuilder")
    return _slot(builder and (lambda: builder(groups=list(groups))), list(groups), [], lambda: "passthrough",
                 "engineered_features", fallbacks, "modules/feature_engineering.py")


def _imputers(run_cfg: dict, fallbacks: list[str]):
    """(numeric imputer, categorical imputer); "passthrough" where the config asks for none."""
    make_num = optional_attr("missing", "make_numeric_imputer")
    num = "passthrough" if run_cfg["numeric_imputer"] == "none" else _slot(
        make_num and (lambda: make_num(run_cfg["numeric_imputer"], add_indicator=run_cfg["add_missing_indicator"])),
        (run_cfg["numeric_imputer"], run_cfg["add_missing_indicator"]), ("median", False),
        lambda: SimpleImputer(strategy="median"), "numeric_imputer", fallbacks, "modules/missing.py")
    make_cat = optional_attr("missing", "make_categorical_imputer")
    cat_name = run_cfg["categorical_missing"]
    cat = "passthrough" if cat_name == "none" else _slot(
        make_cat and (lambda: make_cat(cat_name)), cat_name, "constant_missing",
        lambda: SimpleImputer(strategy="constant", fill_value="Missing"), "categorical_missing", fallbacks,
        "modules/missing.py")
    return num, cat


def _column_transformer(run_cfg: dict, dense: bool, fallbacks: list[str]) -> ColumnTransformer:
    num_imputer, cat_imputer = _imputers(run_cfg, fallbacks)
    high = run_cfg["high_cardinality_cols"]
    return ColumnTransformer(
        [("num", Pipeline([("impute", num_imputer), ("scale", make_scaler(run_cfg["scaler"])),
                           ("pca", make_pca(run_cfg["pca_variance"]))]), make_column_selector(dtype_include="number")),
         ("cat", Pipeline([("impute", cat_imputer),
                           ("encode", _encoder(run_cfg["encoder"], run_cfg, dense, fallbacks, "encoder"))]),
          CategoricalColumns(high, high=False)),
         ("cat_high", Pipeline([("impute", _clone_or_pass(cat_imputer)),
                                ("encode", _encoder(run_cfg["high_cardinality_encoder"], run_cfg, dense, fallbacks,
                                                    "high_cardinality_encoder"))]),
          CategoricalColumns(high, high=True))],
        sparse_threshold=0 if dense else 0.3)


def _check_nan_rules(run_cfg: dict, entry: dict) -> None:
    if run_cfg["numeric_imputer"] != "none":
        return
    if not entry.get("nan_ok", False):
        raise ValueError(f"numeric_imputer: none leaves NaN, which model '{run_cfg['model']}' does not accept")
    if run_cfg["pca_variance"] is not None:
        raise ValueError("PCA cannot take NaN: numeric_imputer: none cannot go with pca_variance")


def assemble(run_cfg: dict, registry: dict | None = None) -> tuple[Pipeline, list[str]]:
    """Return (pipeline, names of slots that used a fallback)."""
    registry = collect_models() if registry is None else registry
    entry = model_entry(run_cfg["model"], registry)
    _check_nan_rules(run_cfg, entry)
    fallbacks: list[str] = []
    selection = run_cfg["feature_selection"]
    pandas_out = selection is not None and "mutual_info" in str(selection)  # E9 reads column names: discrete_mask
    # Random Forest takes NaN only in a dense matrix; pair numeric_imputer: none with a compact encoder (ordinal_nan)
    dense = entry.get("dense", False) or pandas_out or run_cfg["numeric_imputer"] == "none"
    clean_step = _clean_step(run_cfg, fallbacks)
    features = _feature_step(run_cfg, fallbacks)
    prep = _column_transformer(run_cfg, dense, fallbacks)
    if pandas_out:
        prep.set_output(transform="pandas")
    make_selector = optional_attr("feature_selection", "make_selector")
    select = "passthrough" if selection is None else _slot(
        make_selector and (lambda: make_selector(selection)), selection, None, None, "feature_selection", fallbacks,
        "modules/feature_selection.py")
    model = entry["make"]()
    if run_cfg["model_params"]:
        model.set_params(**run_cfg["model_params"])
    pipe = Pipeline([("clean", clean_step), ("features", features), ("prep", prep), ("select", select),
                     ("model", model)])
    return pipe, fallbacks


def _clone_or_pass(step):
    return step if isinstance(step, str) else clone(step)
