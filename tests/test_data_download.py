import hashlib

import numpy as np
import pandas as pd
import pytest
import yaml

from modules.data_download import (
    DATA_DIR,
    SPLIT_PATH,
    create_split_file,
    fetch_dataset,
    holdout_split,
    load_kick,
)


def _write_config(tmp_path, source, sha256, n_rows=6, n_positive=2):
    config = {
        "kick": {
            "url": source.as_uri(),
            "filename": "kick.pq",
            "sha256": sha256,
            "target": "IsBadBuy",
            "n_rows": n_rows,
            "n_features": 2,
            "n_positive": n_positive,
        }
    }
    path = tmp_path / "datasets.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def tiny_kick(tmp_path):
    """A six-row parquet shaped like Kick, with the label stored as category '0'/'1' as OpenML does."""
    df = pd.DataFrame({
        "IsBadBuy": pd.Categorical(["0", "1", "0", "0", "1", "0"]),
        "VehOdo": [1, 2, 3, 4, 5, 6],
        "Make": ["A", "B", "A", "C", "B", "A"],
    })
    source = tmp_path / "source.pq"
    df.to_parquet(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    return source, _write_config(tmp_path, source, sha)


def test_fetch_downloads_once_and_checks_sha256(tmp_path, tiny_kick):
    source, config = tiny_kick
    data_dir = tmp_path / "data"

    path = fetch_dataset("kick", config_path=config, data_dir=data_dir)
    source.unlink()  # a second call must reuse the local copy, not download again
    again = fetch_dataset("kick", config_path=config, data_dir=data_dir)

    assert path == again == data_dir / "kick.pq"
    assert not list(data_dir.glob("*.part"))


def test_fetch_rejects_wrong_sha256_and_deletes_file(tmp_path, tiny_kick):
    source, _ = tiny_kick
    config = _write_config(tmp_path, source, "0" * 64)
    data_dir = tmp_path / "data"

    with pytest.raises(ValueError, match="sha256 mismatch"):
        fetch_dataset("kick", config_path=config, data_dir=data_dir)
    assert not (data_dir / "kick.pq").exists()


def test_fetch_stops_on_corrupt_local_copy(tmp_path, tiny_kick):
    _, config = tiny_kick
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "kick.pq").write_bytes(b"not the dataset")

    with pytest.raises(ValueError, match="Delete it and run again"):
        fetch_dataset("kick", config_path=config, data_dir=data_dir)


def test_fetch_unknown_dataset_raises(tiny_kick):
    _, config = tiny_kick
    with pytest.raises(KeyError):
        fetch_dataset("adult", config_path=config)


def test_load_kick_returns_int_labels(tiny_kick):
    source, config = tiny_kick

    X, y = load_kick(source, config_path=config)

    assert list(X.columns) == ["VehOdo", "Make"]
    assert y.dtype.kind == "i" and y.tolist() == [0, 1, 0, 0, 1, 0]


def test_load_kick_rejects_unexpected_shape(tmp_path, tiny_kick):
    source, _ = tiny_kick
    config = _write_config(tmp_path, source, "unused", n_rows=7)
    with pytest.raises(ValueError, match="expected 7 rows"):
        load_kick(source, config_path=config)


def test_split_is_stratified_disjoint_and_complete(tmp_path):
    y = pd.Series([0] * 80 + [1] * 20)
    path = create_split_file(y, test_size=0.2, seed=2026, path=tmp_path / "split.json")

    train_idx, test_idx = holdout_split(y, path=path)

    assert len(test_idx) == 20 and y.iloc[test_idx].sum() == 4
    assert np.intersect1d(train_idx, test_idx).size == 0
    assert np.array_equal(np.sort(np.concatenate([train_idx, test_idx])), np.arange(100))


def test_split_file_is_never_overwritten(tmp_path):
    y = pd.Series([0, 1] * 10)
    path = create_split_file(y, path=tmp_path / "split.json")
    with pytest.raises(FileExistsError):
        create_split_file(y, path=path)


def test_holdout_split_rejects_wrong_row_count(tmp_path):
    path = create_split_file(pd.Series([0, 1] * 10), path=tmp_path / "split.json")
    with pytest.raises(ValueError, match="made for 20 rows"):
        holdout_split(pd.Series([0, 1] * 11), path=path)


def test_holdout_split_rejects_labels_that_do_not_match(tmp_path):
    y = pd.Series([0] * 16 + [1] * 4)
    path = create_split_file(y, path=tmp_path / "split.json")  # 4 test rows, 1 of them positive
    with pytest.raises(ValueError, match="positive labels"):
        holdout_split(pd.Series([0] * 20), path=path)


@pytest.mark.skipif(not (DATA_DIR / "dataset_41162.pq").exists(), reason="real Kick file not downloaded")
def test_committed_split_matches_real_data():
    X, y = load_kick(DATA_DIR / "dataset_41162.pq")
    train_idx, test_idx = holdout_split(y)
    assert len(test_idx) == 14597
    assert abs(y.iloc[test_idx].mean() - y.mean()) < 0.001
    assert SPLIT_PATH.exists()
