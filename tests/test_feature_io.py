"""Smoke tests for modules/feature_io.py.

Owner: Quang Anh (AN2.1)
Rules: < 200 lines per file, < 50 lines per function.
"""

from pathlib import Path
import json
import numpy as np
import scipy.sparse as sp

from modules.feature_io import (
    compute_sha256,
    load_csr_h5,
    load_dense,
    save_csr_h5,
    save_dense,
    write_manifest,
    export_pipeline_features,
)


def test_dense_save_and_load(tmp_path: Path) -> None:
    """Verify dense float32 array save and load round-trip."""
    arr = np.random.randn(50, 8).astype(np.float64)
    file_path = tmp_path / "test_dense.npy"

    saved_path = save_dense(file_path, arr)
    assert saved_path.exists()

    loaded = load_dense(saved_path)
    assert loaded.dtype == np.float32
    assert loaded.shape == (50, 8)
    assert np.allclose(arr.astype(np.float32), loaded)


def test_csr_h5_save_and_load(tmp_path: Path) -> None:
    """Verify CSR sparse matrix save and load round-trip via HDF5."""
    dense = np.array([
        [0.0, 1.5, 0.0, 0.0],
        [2.0, 0.0, 3.1, 0.0],
        [0.0, 0.0, 0.0, 4.2],
    ], dtype=np.float32)
    csr = sp.csr_matrix(dense)
    file_path = tmp_path / "test_sparse.h5"

    saved_path = save_csr_h5(file_path, csr)
    assert saved_path.exists()

    loaded = load_csr_h5(saved_path)
    assert sp.isspmatrix_csr(loaded)
    assert loaded.shape == (3, 4)
    assert np.allclose(loaded.toarray(), dense)
    assert np.array_equal(csr.indices, loaded.indices)
    assert np.array_equal(csr.indptr, loaded.indptr)


def test_manifest_and_sha256(tmp_path: Path) -> None:
    """Check manifest generation and verify that recorded sha256 matches file."""
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    feature_file = tmp_path / "features" / "kick__test__train.npy"
    save_dense(feature_file, arr)

    actual_hash = compute_sha256(feature_file)
    manifest_path = tmp_path / "features" / "manifest.json"

    write_manifest(
        manifest_path=manifest_path,
        config_name="test_config",
        files_info=[{
            "path": feature_file,
            "shape": arr.shape,
        }],
    )

    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "test_config" in data
    entry = data["test_config"]["files"][0]
    assert entry["sha256"] == actual_hash
    assert entry["shape"] == [2, 2]
    assert entry["file"] == "kick__test__train.npy"


def test_export_fits_train_only_and_preserves_label_order(tmp_path, monkeypatch):
    """A heldout outlier must not affect learned statistics; export never fits a model."""
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import modules.experiment_runner as runner

    scaler = StandardScaler()
    pipe = Pipeline([("prep", scaler), ("model", "passthrough")])
    monkeypatch.setattr(runner, "build_pipeline", lambda config: pipe)
    train = pd.DataFrame({"x": [0., 2., 4.]})
    test = pd.DataFrame({"x": [100.]})
    yt, ys = np.array([1, 0, 1]), np.array([0])
    result = export_pipeline_features({}, train, yt, test, ys, tmp_path)
    np.testing.assert_array_equal(scaler.mean_, [2.])
    np.testing.assert_array_equal(load_dense(tmp_path / "kick-final_train_y.npy"), yt)
    np.testing.assert_array_equal(load_dense(tmp_path / "kick-final_test_y.npy"), ys)
    actual = load_csr_h5(tmp_path / "kick-final_test.h5")
    assert actual.shape == (1, 1)
    np.testing.assert_allclose(actual.toarray(), scaler.transform(test), rtol=1e-6)
    assert len(result["files"]) == 4
