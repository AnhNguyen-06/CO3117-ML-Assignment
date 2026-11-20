# Colab cell for Bảo: reduced-scope E3/E4, TabNet validation curves,
# one final test evaluation, and TabNet train/test representations.
# Run in a fresh Colab runtime. The test set is evaluated once near the end.

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

# ---------- Clone branch bao ----------
REPO_URL = "https://github.com/AnhNguyen-06/co3117-ml-assignment.git"
BRANCH = "bao"
REPO_DIR = Path("/content/co3117-ml-assignment-bao")

try:
    from google.colab import userdata, files
    GH_TOKEN = userdata.get("GH_TOKEN") or ""
except Exception as exc:
    raise RuntimeError("Cell này cần chạy trên Google Colab.") from exc

if REPO_DIR.exists():
    raise RuntimeError(f"{REPO_DIR} đã tồn tại. Hãy dùng Colab runtime mới.")

clone_url = REPO_URL
if GH_TOKEN:
    clone_url = REPO_URL.replace(
        "https://", f"https://x-access-token:{GH_TOKEN}@", 1
    )
clone_result = subprocess.run(
    ["git", "clone", "--depth", "1", "--single-branch", "--branch", BRANCH,
     clone_url, str(REPO_DIR)], capture_output=True, text=True,
)
if clone_result.returncode:
    error = clone_result.stderr.replace(GH_TOKEN, "***") if GH_TOKEN else clone_result.stderr
    raise RuntimeError("Clone thất bại:\n" + error)
subprocess.run(["git", "-C", str(REPO_DIR), "remote", "set-url", "origin", REPO_URL], check=True)
os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))
print("Repo:", REPO_DIR)
print("Commit:", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip())

# ---------- Dependencies and project tests ----------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "pytest"],
    check=True,
)
subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO_DIR, check=True)
print("Test suite: PASSED")

# ---------- Upload and verify the project's Kick Parquet ----------
print("Chọn file dataset_41162.pq để upload.")
uploaded = files.upload()
pq_names = [name for name in uploaded if name.lower().endswith(".pq")]
if len(pq_names) != 1:
    raise ValueError("Hãy upload đúng một file .pq.")
pq_bytes = uploaded[pq_names[0]]
expected_sha256 = "0cc49df3b51fbf8ad91f99d554304c3e50b82e03ce2e5d929094894a6fd9e310"
actual_sha256 = hashlib.sha256(pq_bytes).hexdigest()
if actual_sha256 != expected_sha256:
    raise ValueError(
        f"SHA-256 không khớp. Nhận được {actual_sha256}; mong đợi {expected_sha256}."
    )
data_dir = REPO_DIR / "data"
data_dir.mkdir(parents=True, exist_ok=True)
parquet_path = data_dir / "dataset_41162.pq"
parquet_path.write_bytes(pq_bytes)

from modules.config import load_config
from modules.data_download import load_kick

cfg = load_config("configs/kick.yaml")
# The public `bao` branch at f4074df predates the reduced E3/E4 grids.
# Define the current required grids here so the script works without changing
# the checked-out branch or its tracked config file.
cfg.setdefault("grid", {})
cfg["grid"]["E3"] = {
    "scaler": ["none", "standard", {"minmax": [0, 1]}, {"minmax": [-1, 1]}],
    "model": ["logreg", "linear_svm"],
}
cfg["grid"]["E4"] = {
    "pca_variance": [None, 0.90, 0.95],
    "model": ["logreg", "linear_svm", "random_forest"],
}
X, y = load_kick(parquet_path)
print("Parquet SHA-256: PASSED | dataset:", X.shape, "| positive:", int(y.sum()))

# ---------- Fixed train/test split; use train only for E3/E4 ----------
from modules.data_download import holdout_split

train_idx, test_idx = holdout_split(y)
X_train, y_train = X.iloc[train_idx], y.iloc[train_idx].to_numpy()
print("Train rows:", len(train_idx), "| reserved test rows:", len(test_idx))

# ---------- E3/E4 grids and figures ----------
from modules.experiment_runner import run_batch, build_pipeline
from modules.plotting import plot_ablation, save_fig

Path("reports/results").mkdir(parents=True, exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)
for batch in ("E3", "E4"):
    results = run_batch(batch, cfg, X_train, y_train, run_by="Bao")
    results.to_csv(f"reports/results/{batch}.csv", index=False)
    fig, _ = plot_ablation(results, batch=batch, metric="f1_macro")
    save_fig(fig, f"{batch}_ablation")
    print(f"{batch}: {len(results)} dòng trong CSV; đã lưu hình ablation.")

# Count PCA dimensions on the same training rows and save a cumulative variance plot.
import matplotlib.pyplot as plt

pca_records = []
pca_models = []
for variance in (0.90, 0.95):
    pca_cfg = {
        **cfg["defaults"],
        "pca_variance": variance,
        "model": "logreg",
        "model_params": {},
        "high_cardinality_cols": list(cfg["high_cardinality_cols"]),
    }
    pca_pipe = build_pipeline(pca_cfg)
    pca_pipe.fit(X_train, y_train)
    pca = pca_pipe.named_steps["prep"].named_transformers_["num"].named_steps["pca"]
    pca_records.append({
        "variance_target": variance,
        "n_components": int(pca.n_components_),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    })
    pca_models.append((variance, pca))
pca_table = Path("reports/results/E4_pca_components.csv")
import pandas as pd
pca_df = pd.DataFrame(pca_records)
pca_df.to_csv(pca_table, index=False)

fig, ax = plt.subplots(figsize=(7, 4.5))
for variance, pca in pca_models:
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker="o",
            label=f"PCA target {variance:.0%}")
ax.set(xlabel="Number of components", ylabel="Cumulative explained variance",
       title="E4 PCA explained variance")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/E4_scree.png", dpi=300, bbox_inches="tight")
plt.show()
print(pca_df)

# ---------- Final TabNet model; validation only for model selection ----------
# This is the exact recorded E7 row with strongest F1-macro and near-best AUC.
tabnet_cfg = {
    "n_d": 16, "n_a": 16, "n_steps": 4, "gamma": 1.5,
    "lambda_sparse": 1e-4, "lr": 0.02,
    "scheduler_step_size": 10, "scheduler_gamma": 0.9,
    "batch_size": 1024, "virtual_batch_size": 128,
    "max_epochs": 60, "patience": 10, "seed": 42,
    "weights": 0, "cat_emb_dim_override": None,
}

from modules.tabnet_data import prepare_tabnet_data
from modules.tabnet_pipeline import train_tabnet

def load_kick_split(split_json_path, expected_n_rows=None):
    """Read committed test indices; compatible with the older bao branch."""
    with Path(split_json_path).open(encoding="utf-8") as split_file:
        split_info = json.load(split_file)
    n_rows = int(split_info["n_rows"])
    if expected_n_rows is not None and n_rows != expected_n_rows:
        raise ValueError(f"Split has {n_rows} rows; expected {expected_n_rows}.")
    fixed_test_idx = np.asarray(split_info["test_idx"], dtype=np.int64)
    if len(fixed_test_idx) != int(split_info["n_test"]):
        raise ValueError("Committed split test_idx length does not match n_test.")
    if len(np.unique(fixed_test_idx)) != len(fixed_test_idx):
        raise ValueError("Committed split contains duplicate test indices.")
    train_pool_idx = np.setdiff1d(np.arange(n_rows, dtype=np.int64), fixed_test_idx)
    return train_pool_idx, fixed_test_idx, split_info

raw_df = X.copy()
raw_df["IsBadBuy"] = np.asarray(y, dtype=np.int64)
bundle = prepare_tabnet_data(
    raw_df,
    target_col="IsBadBuy",
    split_json_path="configs/split_kick.json",
    val_size=0.10,
    seed=42,
    zero_price_as_missing=cfg["defaults"]["zero_price_as_missing"],
    drop_sparse=cfg["defaults"]["drop_sparse"],
    include_test=True,
)
model, train_info = train_tabnet(bundle, tabnet_cfg, weights=tabnet_cfg["weights"])
print("TabNet config:", tabnet_cfg)
print("Validation AUC:", train_info["best_valid_auc"], "| epochs:", train_info["epochs_run"])

# Save train loss and train/validation AUC curves from this fit.
history = model.history
loss_values = list(history["loss"])
train_auc = list(history["train_auc"])
valid_auc = list(history["valid_auc"])
epochs = np.arange(1, len(loss_values) + 1)
fig, ax_loss = plt.subplots(figsize=(8, 5))
ax_loss.plot(epochs, loss_values, color="tab:blue", label="Train loss")
ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Train loss", color="tab:blue")
ax_auc = ax_loss.twinx()
ax_auc.plot(epochs, train_auc, "--", color="tab:green", label="Train AUC")
ax_auc.plot(epochs, valid_auc, color="tab:orange", label="Validation AUC")
ax_auc.set_ylabel("AUC")
ax_auc.set_ylim(0, 1)
lines = ax_loss.get_lines() + ax_auc.get_lines()
ax_loss.legend(lines, [line.get_label() for line in lines], loc="best")
ax_loss.set_title("TabNet train loss and validation AUC")
fig.tight_layout()
fig.savefig("reports/figures/E7_curves.png", dpi=300, bbox_inches="tight")
plt.show()

# Save/load and repeat-seed checks on validation only; these do not access test labels.
import tempfile
from modules.tabnet_pipeline import make_tabnet

valid_prob = model.predict_proba(bundle.X_val)[:, 1]
with tempfile.TemporaryDirectory() as temp_dir:
    saved_path = model.save_model(str(Path(temp_dir) / "tabnet_final"))
    restored = make_tabnet(bundle, tabnet_cfg)
    restored.load_model(saved_path)
    restored_prob = restored.predict_proba(bundle.X_val)[:, 1]
np.testing.assert_allclose(valid_prob, restored_prob, rtol=0, atol=1e-6)
repeat_model, _ = train_tabnet(bundle, tabnet_cfg, weights=tabnet_cfg["weights"])
repeat_prob = repeat_model.predict_proba(bundle.X_val)[:, 1]
np.testing.assert_allclose(valid_prob, repeat_prob, rtol=0, atol=1e-6)
print("Save/load and same-seed validation reproducibility: PASSED")

# ---------- Test evaluation: run this section once only ----------
# Do not tune config or threshold using these values. Default threshold is 0.5.
if bundle.X_test is None or bundle.y_test is None:
    raise RuntimeError("Test partition is missing from the TabNet bundle.")
test_score = model.predict_proba(bundle.X_test)[:, 1]
test_pred = (test_score >= 0.5).astype(np.int64)
y_test = np.asarray(bundle.y_test, dtype=np.int64)
_, official_test_idx, _ = load_kick_split(
    "configs/split_kick.json", expected_n_rows=len(raw_df)
)
if len(official_test_idx) != len(y_test):
    raise ValueError("Test indices and predictions have different lengths.")

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
e6 = pd.DataFrame([{
    "model": "tabnet",
    "accuracy_default": accuracy_score(y_test, test_pred),
    "precision_kick_default": precision_score(y_test, test_pred, zero_division=0),
    "recall_kick_default": recall_score(y_test, test_pred, zero_division=0),
    "f1_macro_default": f1_score(y_test, test_pred, labels=[0, 1], average="macro", zero_division=0),
    "roc_auc_default": roc_auc_score(y_test, test_score),
    "fit_time_s": train_info["fit_time_s"],
}])
preds = pd.DataFrame({
    "test_idx": official_test_idx,
    "y_true": y_test,
    "score": test_score,
    "pred_default": test_pred,
})
Path("reports/results/E6").mkdir(parents=True, exist_ok=True)
Path("reports/results/preds").mkdir(parents=True, exist_ok=True)
e6.to_csv("reports/results/E6/tabnet.csv", index=False)
preds.to_csv("reports/results/preds/tabnet.csv", index=False)
print("Saved final test result and predictions.")
display(e6)

# ---------- Encoder representation before final_mapping; save train and test ----------
mapping_layers = [
    (name, layer) for name, layer in model.network.named_modules()
    if name.endswith("final_mapping")
]
if len(mapping_layers) != 1:
    raise RuntimeError(f"Expected one final_mapping layer; found {[n for n, _ in mapping_layers]}.")
mapping_name, final_mapping = mapping_layers[0]

def capture_final_mapping_input(array):
    captured = []
    def hook(_module, inputs):
        captured.append(inputs[0].detach().cpu().numpy())
    handle = final_mapping.register_forward_pre_hook(hook)
    try:
        model.network.eval()
        with __import__("torch").no_grad():
            model.network(__import__("torch").as_tensor(array, dtype=__import__("torch").float32))
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"final_mapping hook called {len(captured)} times.")
    return captured[0].astype(np.float32)

train_repr = capture_final_mapping_input(bundle.X_train)
test_repr = capture_final_mapping_input(bundle.X_test)
Path("features").mkdir(parents=True, exist_ok=True)
np.save("features/tabnet_train.npy", train_repr)
np.save("features/tabnet_test.npy", test_repr)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

manifest = {
    "config": tabnet_cfg,
    "representation": f"input to {mapping_name}",
    "files": [],
}
for name in ("features/tabnet_train.npy", "features/tabnet_test.npy"):
    manifest["files"].append({
        "path": name,
        "shape": list(np.load(name, mmap_mode="r").shape),
        "sha256": sha256_file(name),
    })
Path("features/tabnet_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
print("Representation shapes:", train_repr.shape, test_repr.shape)

# ---------- Download requested outputs ----------
outputs = [
    "reports/results/E3.csv", "reports/results/E4.csv",
    "reports/results/E4_pca_components.csv",
    "reports/figures/E3_ablation.png", "reports/figures/E4_ablation.png",
    "reports/figures/E4_scree.png", "reports/figures/E7_curves.png",
    "reports/results/E6/tabnet.csv", "reports/results/preds/tabnet.csv",
    "features/tabnet_train.npy", "features/tabnet_test.npy",
    "features/tabnet_manifest.json",
]
with zipfile.ZipFile("bao_colab_outputs.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for name in outputs:
        if Path(name).exists():
            archive.write(name)
files.download("bao_colab_outputs.zip")
print("Hoàn tất.")
