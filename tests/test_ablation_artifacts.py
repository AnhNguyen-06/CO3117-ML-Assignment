"""Current-grid filtering prevents archived results silently entering new tables."""
import json

import pandas as pd
import pytest

from modules.ablation_artifacts import current_results
from modules.config import load_config
from modules.experiment_runner import config_hash, expand_grid


def test_current_results_requires_every_current_config(tmp_path):
    cfg = load_config("configs/kick.yaml")
    runs = expand_grid("E2", cfg)
    rows = [{"batch": "E2", "config_hash": config_hash(c), "config": json.dumps(c)} for c in runs]
    old = {**runs[0], "feature_selection": None}
    archived = {"batch": "E2", "config_hash": config_hash(old), "config": json.dumps(old)}
    pd.DataFrame([*rows[:2], archived]).to_csv(tmp_path / "E2.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        current_results("E2", cfg, tmp_path)
    assert len(current_results("E2", cfg, tmp_path, require_complete=False)) == 2
    pd.DataFrame([*rows, archived]).to_csv(tmp_path / "E2.csv", index=False)
    found = current_results("E2", cfg, tmp_path)
    assert set(found.config_hash) == {config_hash(c) for c in runs}


@pytest.mark.parametrize("batch", ["E3", "E4"])
def test_scaling_results_prefer_current_hash_among_legacy_rows(tmp_path, batch):
    cfg = load_config("configs/kick.yaml")
    runs = expand_grid(batch, cfg)
    old = [{**run, "feature_selection": None} for run in runs]
    foreign = {**runs[1], "feature_selection": {"method": "mutual_info"}}
    rows = [
        {"batch": batch, "config_hash": config_hash(c), "config": json.dumps(c)}
        for c in [runs[0], *old, foreign]
    ]
    path = tmp_path / f"{batch}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    original = path.read_bytes()
    found = current_results(batch, cfg, tmp_path)
    assert set(found.config_hash) == {config_hash(runs[0]), *(config_hash(c) for c in old[1:])}
    assert path.read_bytes() == original

    rows[0]["config"] = json.dumps(runs[1])
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="does not match its hash"):
        current_results(batch, cfg, tmp_path)
