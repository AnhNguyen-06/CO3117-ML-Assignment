# AN2.1 — feature export handoff

The six feature files are built from the fixed split on the frozen configuration
of `9322aad`. The traditional train and test CSR matrices have shapes
`(58386, 1254)` and `(14597, 1254)`. Each label array matches its split in order.

After preprocessing is reviewed and frozen, run this from the repository root on the approved commit.

```python
from modules.config import load_config
from modules.data_download import fetch_dataset, holdout_split, load_kick
from modules.feature_io import export_pipeline_features

cfg = load_config("configs/kick.yaml")
X, y = load_kick(fetch_dataset(cfg["dataset"]))
train_idx, test_idx = holdout_split(y)
final_cfg = {**cfg["defaults"], "high_cardinality_cols": cfg["high_cardinality_cols"]}
manifest = export_pipeline_features(
    final_cfg, X.iloc[train_idx], y.iloc[train_idx],
    X.iloc[test_idx], y.iloc[test_idx],
    output_dir="features", config_name="kick-final",
)
```

The exporter constructs `build_pipeline(final_cfg)[:-1]`, calls fit_transform only
on train and transform only on heldout rows, then writes:

- `kick-final_train.h5`, `kick-final_test.h5`: CSR `data`, `indices`, `indptr`, `shape`.
- `kick-final_train_y.npy`, `kick-final_test_y.npy`: labels in input row order.
- `manifest.json`: paths, shapes, SHA-256, pipeline config/hash and fit scope.

Floating features use float32 storage. The labeled arrays keep integer dtype;
load with `allow_pickle=False`. A synthetic outlier test checks that heldout data
cannot change the fitted mean. Generic `.npy`, CSR and manifest round-trip checks
are retained from the earlier implementation.

Download `.h5`/`.npy` from [features-v1](https://github.com/AnhNguyen-06/CO3117-ML-Assignment/releases/tag/features-v1)
and place them under `features/` with their two manifests.

For the Release handoff, keep both manifests and the six binary files together:
the four `kick-final_*` files above plus `tabnet_train.npy` and `tabnet_test.npy`.
The two TabNet files received on 22/11 match the manifest from PR #24
(`fee10bb`), including SHA-256 and shapes `(58386, 16)` and `(14597, 16)`. In the repository checkout or submission
zip, place the binaries under `features/` so the manifest paths resolve.
Recheck SHA-256 and row counts on the downloaded assets before packaging.

For AN4.2, take the reviewed notebook with verified output, the modules, the
report and its evidence, and the downloaded feature files with their manifests.
Preserve the agreed directory structure and extract the zip to check it before
handing it to Thành. The input PDF, local audit notebooks and private workspace
notes are outside the submission.
