"""I/O utilities for saving and loading dense (.npy) and sparse (.h5) feature matrices.

Owner: Quang Anh (AN2.1); restored from the preserved W4 implementation.
Rules: < 200 lines per file, < 50 lines per function.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Union
import hashlib
import json
import h5py
import numpy as np
import scipy.sparse as sp


def save_dense(path: Union[str, Path], array: Any) -> Path:
    """Save array to .npy file. Cast floating-point data to float32."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array)
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    np.save(out_path, arr)
    return out_path


def load_dense(path: Union[str, Path]) -> np.ndarray:
    """Load dense array from .npy file."""
    return np.load(Path(path), allow_pickle=False)


def save_csr_h5(path: Union[str, Path], csr_mat: Any) -> Path:
    """Save CSR sparse matrix (data, indices, indptr, shape) to HDF5 file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not sp.isspmatrix_csr(csr_mat):
        csr_mat = sp.csr_matrix(csr_mat)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("data", data=csr_mat.data.astype(np.float32))
        f.create_dataset("indices", data=csr_mat.indices)
        f.create_dataset("indptr", data=csr_mat.indptr)
        f.create_dataset("shape", data=np.array(csr_mat.shape, dtype=np.int64))
    return out_path


def load_csr_h5(path: Union[str, Path]) -> sp.csr_matrix:
    """Load CSR sparse matrix from HDF5 file."""
    with h5py.File(Path(path), "r") as f:
        data = f["data"][:]
        indices = f["indices"][:]
        indptr = f["indptr"][:]
        shape = tuple(f["shape"][:])
    return sp.csr_matrix((data, indices, indptr), shape=shape)


def compute_sha256(path: Union[str, Path]) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_manifest(
    manifest_path: Union[str, Path],
    config_name: str,
    files_info: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Write or update manifest.json with feature files metadata."""
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {}
    if manifest_file.exists():
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    created_at = datetime.now(timezone.utc).isoformat()
    entries = []
    for item in files_info:
        file_path = Path(item["path"])
        entry = {
            "file": file_path.name,
            "path": str(file_path).replace("\\", "/"),
            "shape": list(item.get("shape", ())),
            "sha256": item.get("sha256") or compute_sha256(file_path),
            "created_at": created_at,
        }
        entries.append(entry)

    manifest[config_name] = {
        "config": config_name,
        "updated_at": created_at,
        "files": entries,
    }

    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def export_pipeline_features(run_cfg, X_train, y_train, X_test, y_test,
                             output_dir="features", config_name="kick-final"):
    """Export a frozen pipeline: train fit_transform, holdout transform only.

    Call only after the group freezes preprocessing; this function does not
    choose configs or score the test set. Floating features are stored float32.
    Labels retain their integer dtype. No trained classifier is needed.
    """
    from modules.experiment_runner import build_pipeline, config_hash

    if not config_name or Path(config_name).name != config_name or config_name in (".", ".."):
        raise ValueError("config_name must be a single filename component")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Features and labels must have matching row counts")
    prep = build_pipeline(run_cfg)[:-1]
    train = prep.fit_transform(X_train, y_train)
    test = prep.transform(X_test)
    folder, items = Path(output_dir), []
    for split, matrix, labels in (("train", train, y_train), ("test", test, y_test)):
        feature_path = save_csr_h5(folder / f"{config_name}_{split}.h5", matrix)
        label_path = save_dense(folder / f"{config_name}_{split}_y.npy", labels)
        items.extend([{"path": feature_path, "shape": matrix.shape},
                      {"path": label_path, "shape": np.asarray(labels).shape}])
    path = folder / "manifest.json"
    manifest = write_manifest(path, config_name, items)
    manifest[config_name].update({"pipeline_config": run_cfg, "config_hash": config_hash(run_cfg),
                                  "fit_scope": "train only; heldout rows transformed only"})
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest[config_name]
