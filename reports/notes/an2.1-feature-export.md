# AN2.1 — feature export handoff

Implementation restored from the existing local W4 work, extended for the reduced
plan. No actual heldout features have been exported in this development handoff.

After preprocessing is reviewed and frozen, the owner may explicitly run:

```python
from modules.feature_io import export_pipeline_features

# final_cfg is the agreed pipeline configuration, not selected using the test set.
manifest = export_pipeline_features(
    final_cfg, X_train, y_train, X_test, y_test,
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

Do not add `.h5`/`.npy` to Git. AN3.3 uploads the files to `features-v1` together
with Bảo's TabNet representations after finalization; no Release is created here.

For the Release handoff, keep both manifests and the six binary files together:
the four `kick-final_*` files above plus `tabnet_train.npy` and `tabnet_test.npy`.
The two TabNet files received on 22/11 match the PR #24 manifest SHA-256 and
shapes `(58386, 16)` and `(14597, 16)`. In the repository checkout or submission
zip, place the binaries under `features/` so the manifest paths resolve.
Recheck SHA-256 and row counts on the downloaded assets before packaging.

For AN4.2, take the reviewed notebook with verified output, the modules, the
report and its evidence, and the downloaded feature files with their manifests.
Preserve the agreed directory structure and extract the zip to check it before
handing it to Thành. The input PDF, local audit notebooks and private workspace
notes are outside the submission.
