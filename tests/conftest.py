"""Fixtures shared by the runner tests. The repo root is on sys.path through pytest.ini (pythonpath = .)."""
import pytest

from modules import pipeline_slots
from modules.config import load_config


@pytest.fixture
def cfg():
    c = load_config("configs/kick.yaml")
    c["cv"] = {**c["cv"], "n_splits": 3}
    c["grid"] = {"T": {"model": ["logreg", "dummy"]}}
    return c


@pytest.fixture
def no_cleaning(monkeypatch):
    """Hide modules/cleaning.py as if Thành's PR were not merged, whatever the branch holds."""
    real = pipeline_slots.optional_attr
    monkeypatch.setattr(pipeline_slots, "optional_attr",
                        lambda module, attr: None if module == "cleaning" else real(module, attr))
