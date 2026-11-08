"""Model registry for the runner: the built-in dummy plus MODELS of every models_*.py on the branch.

Contract of a MODELS entry (docs/huong-dan/README.md): "make" builds the estimator, "dense" whether it needs a dense
matrix, "nan_ok" whether it accepts NaN, "score" proba|decision, optional "max_rows", and optional "fit_params":
a function y -> dict passed to Pipeline.fit, e.g. {"model__sample_weight": weights} for the MLP.
"""
from __future__ import annotations

import importlib

from sklearn.dummy import DummyClassifier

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
