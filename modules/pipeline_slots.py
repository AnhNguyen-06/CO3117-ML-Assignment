"""Build the sklearn Pipeline for one run config, slot by slot (used by experiment_runner).

Order: clean -> FeatureBuilder -> ColumnTransformer [numeric: imputer -> scaler -> PCA; categorical: imputer ->
encoder, high-cardinality columns with their own encoder] -> feature selection -> model.
Each slot imports its owner's function. While that module is not on the branch being run, a slot whose config
value equals the v0 default falls back to plain scikit-learn and the slot name goes into the CSV `notes`; any other
value raises, because the fallback cannot honour it. Table of slots and fallbacks: docs/huong-dan/README.md.
"""
from __future__ import annotations

import importlib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from modules.scaling_reduction import make_pca, make_scaler

MODEL_FILES = ("models_linear", "models_tree", "models_knn_nb", "models_mlp")
BUILTIN_MODELS = {  # the E0 floor needs no owner
    "dummy": {"make": lambda: DummyClassifier(strategy="most_frequent", random_state=42),
              "dense": False, "nan_ok": True, "score": "proba"},
}


def optional_attr(module: str, attr: str):
    """Return modules.<module>.<attr>, or None when the module file is not there yet.

    Only a missing module counts as "not there": an import error raised inside an existing module surfaces.
    """
    name = f"modules.{module}"
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return None
    if not hasattr(mod, attr):
        raise AttributeError(f"{name} exists but has no {attr}; see the interface table in docs/huong-dan/README.md")
    return getattr(mod, attr)


def collect_models() -> dict:
    """Merge MODELS from every models_*.py present; a name defined twice is an error."""
    registry = dict(BUILTIN_MODELS)
    for module in MODEL_FILES:
        models = optional_attr(module, "MODELS") or {}
        clash = set(models) & set(registry)
        if clash:
            raise ValueError(f"Model names {sorted(clash)} in modules/{module}.py are already defined elsewhere")
        registry.update(models)
    return registry


def model_entry(name: str, registry: dict) -> dict:
    if name not in registry:
        raise ValueError(f"Model '{name}' is not in any MODELS (known: {sorted(registry)}); "
                         "its models_*.py file may not be merged yet")
    return registry[name]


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


def assemble(run_cfg: dict, registry: dict | None = None) -> tuple[Pipeline, list[str]]:
    """Return (pipeline, names of slots that used a fallback)."""
    registry = collect_models() if registry is None else registry
    entry = model_entry(run_cfg["model"], registry)
    fallbacks: list[str] = []
    no_impute = run_cfg["numeric_imputer"] == "none"
    if no_impute and not entry.get("nan_ok", False):
        raise ValueError(f"numeric_imputer: none leaves NaN, which model '{run_cfg['model']}' does not accept")
    if no_impute and run_cfg["pca_variance"] is not None:
        raise ValueError("PCA cannot take NaN: numeric_imputer: none cannot go with pca_variance")
    selection = run_cfg["feature_selection"]
    pandas_out = selection is not None and "mutual_info" in str(selection)  # E9 needs the cat__ column names
    # Random Forest takes NaN only in a dense matrix; pair numeric_imputer: none with a compact encoder (ordinal_nan)
    dense = entry.get("dense", False) or pandas_out or no_impute

    clean = optional_attr("cleaning", "clean")
    if clean is not None:
        clean_step = FunctionTransformer(clean, kw_args={"zero_price_as_missing": run_cfg["zero_price_as_missing"],
                                                         "drop_sparse": run_cfg["drop_sparse"]})
    elif run_cfg["drop_sparse"]:
        raise ValueError("drop_sparse: true needs modules/cleaning.py, which is not on this branch")
    else:
        clean_step = FunctionTransformer(_drop_wheeltypeid)
        fallbacks.append("clean")

    groups = run_cfg["engineered_features"]
    builder = optional_attr("feature_engineering", "FeatureBuilder")
    features = _slot(builder and (lambda: builder(groups=list(groups))), list(groups), [], lambda: "passthrough",
                     "engineered_features", fallbacks, "modules/feature_engineering.py") if groups else "passthrough"

    make_num = optional_attr("missing", "make_numeric_imputer")
    num_imputer = "passthrough" if no_impute else _slot(
        make_num and (lambda: make_num(run_cfg["numeric_imputer"], add_indicator=run_cfg["add_missing_indicator"])),
        (run_cfg["numeric_imputer"], run_cfg["add_missing_indicator"]), ("median", False),
        lambda: SimpleImputer(strategy="median"), "numeric_imputer", fallbacks, "modules/missing.py")
    make_cat = optional_attr("missing", "make_categorical_imputer")
    cat_name = run_cfg["categorical_missing"]
    cat_imputer = "passthrough" if cat_name == "none" else _slot(
        make_cat and (lambda: make_cat(cat_name)), cat_name, "constant_missing",
        lambda: SimpleImputer(strategy="constant", fill_value="Missing"), "categorical_missing", fallbacks,
        "modules/missing.py")

    high = run_cfg["high_cardinality_cols"]
    prep = ColumnTransformer(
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
