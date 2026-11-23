"""Export and verify train/test TabNet encoder representations."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def _find_final_mapping(model):
    layers = [(name, layer) for name, layer in model.network.named_modules()
              if name.endswith("final_mapping")]
    if len(layers) != 1:
        raise RuntimeError(f"Expected one final_mapping layer; found {[name for name, _ in layers]}.")
    return layers[0]


def _capture_mapping_input(model, layer, values):
    captured = []

    def capture(_module, inputs):
        captured.append(inputs[0].detach().cpu().numpy())

    handle = layer.register_forward_pre_hook(capture)
    try:
        model.network.eval()
        with torch.no_grad():
            model.network(torch.as_tensor(values, dtype=torch.float32))
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"final_mapping hook ran {len(captured)} times.")
    return captured[0].astype(np.float32)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_train_representation(fit_repr, val_repr, fit_indices, val_indices):
    indices = np.concatenate([fit_indices, val_indices])
    values = np.vstack([fit_repr, val_repr])
    order = np.argsort(indices)
    indices, values = indices[order], values[order]
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Train/validation row indices contain duplicates.")
    return indices, values


def _write_manifest(folder, config, name, arrays):
    entries = []
    for relative_path, (path, values, indices) in arrays.items():
        np.save(path, values.astype(np.float32, copy=False))
        entries.append({
            "path": relative_path,
            "shape": list(values.shape),
            "dtype": "float32",
            "sha256": _sha256(path),
            "row_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        })
    manifest = {
        "config": config,
        "representation": f"input to {name}",
        "train_row_order": "ascending original row index in committed train pool",
        "test_row_order": "committed split_kick.json test_idx order",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": entries,
    }
    path = folder / "tabnet_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return manifest


def export_tabnet_representations(
    model, X_fit, X_val, X_test, fit_indices, val_indices, test_indices,
    config, output_dir="features",
):
    """Save encoder inputs for the complete train pool and fixed test split.

    Train rows are returned in ascending original row index. Test rows retain the
    committed split order, matching `test_idx` in the final predictions file.
    """
    fit_indices = np.asarray(fit_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)
    test_indices = np.asarray(test_indices, dtype=np.int64)
    if len(X_fit) != len(fit_indices) or len(X_val) != len(val_indices):
        raise ValueError("Fit/validation arrays and row indices must align.")
    if len(X_test) != len(test_indices):
        raise ValueError("Test array and row indices must align.")

    name, layer = _find_final_mapping(model)
    fit_repr = _capture_mapping_input(model, layer, X_fit)
    val_repr = _capture_mapping_input(model, layer, X_val)
    test_repr = _capture_mapping_input(model, layer, X_test)
    train_indices, train_repr = _ordered_train_representation(
        fit_repr, val_repr, fit_indices, val_indices
    )
    if len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("Test row indices contain duplicates.")

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {
        "features/tabnet_train.npy": (folder / "tabnet_train.npy", train_repr, train_indices),
        "features/tabnet_test.npy": (folder / "tabnet_test.npy", test_repr, test_indices),
    }
    return _write_manifest(folder, config, name, arrays)


def verify_tabnet_manifest(manifest_path="features/tabnet_manifest.json"):
    """Check saved arrays against their manifest shapes, hashes, and finite values."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent if path.parent.name == "features" else path.parent
    for entry in manifest["files"]:
        array_path = root / entry["path"]
        array = np.load(array_path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != entry["shape"]:
            raise ValueError(f"Shape mismatch for {array_path}.")
        if _sha256(array_path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {array_path}.")
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Expected finite float32 data in {array_path}.")
    return manifest
