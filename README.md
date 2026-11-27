# CO3117 Machine Learning — Course Assignment (Group 9, class CC02)

Course: Machine Learning (CO3117) · Semester 1, academic year 2026–2027 (HK261)
Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (VNU-HCM)
Instructor: Trương Vĩnh Lân (lantv@hcmut.edu.vn) · Lecturer in charge: Lê Thành Sách (ltsach@hcmut.edu.vn)

> Work in progress. Sections marked TODO are completed during the project; the submitted version is the tag `v1.0`.

Team rules: [docs/QUY-UOC.md](docs/QUY-UOC.md). Task split and schedule (10–17 November 2026):
[docs/GIAO-VIEC.md](docs/GIAO-VIEC.md). Work on branches through reviewed PRs;
preprocessing was frozen before E5 at `e775adf`. Refer to the course LMS for
the official deadline.

## Team

| Full name | Student ID | Email | Role |
|---|---|---|---|
| Cao Duc Thanh | 2453164 | TODO | EDA; cleaning and missing values (E1a, E1b); Logistic Regression, linear SVM and Random Forest (E5); meeting minutes and submission |
| Nguyen Van Quang Anh | 2452073 | TODO | Repository, notebook and reproducibility; experiment runner and evaluation; encoding and statistical features (E2, E8); final comparison on the test set; feature files |
| Nguyen Ngo Bao | 2452132 | TODO | TabNet deep learning pipeline (E7); scaling and PCA (E3, E4); report lead |

## Objectives

Task 1 (tabular data). Predict whether a used car bought at auction is a "kick" (target `IsBadBuy`), with a traditional machine learning pipeline in which every stage is configurable (EDA, preprocessing, feature extraction and selection, training, evaluation), then compare it with a deep learning pipeline built on TabNet.

## Dataset

- "Don't Get Kicked" (kick), OpenML dataset 41162, licence CC0: https://www.openml.org/d/41162
- Download (parquet): https://data.openml.org/datasets/0004/41162/dataset_41162.pq
- SHA-256: `0cc49df3b51fbf8ad91f99d554304c3e50b82e03ce2e5d929094894a6fd9e310`
- 72,983 rows, 32 features (14 numeric, 18 categorical), binary target `IsBadBuy` (12.3% positive)

## How to run

Open [the notebook on Colab](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb), then select Runtime → Run all. Until the repo is public, members need a Colab secret named `GH_TOKEN` with read access. During PR review, select the PR branch in Colab and set notebook `REF` to that branch. The submitted tag will be recorded after final verification.

The notebook downloads and verifies the public parquet (no Google Drive). With `FULL_RUN = False`, it reads saved CSVs and renders figures. E3/E4 can display compatible legacy CSV rows while retaining their original run metadata. E7 displays the saved TabNet validation runs. E6 checks the saved predictions against the fixed test indices and displays the metrics and confusion matrices. The reviewed E6 table and figure are committed, with `SAVE_E6_ARTIFACTS = False` by default.

On a local CPU machine, from the repository root, use an environment with NumPy, pandas, scikit-learn ≥1.4, SciPy, Matplotlib, PyArrow, PyYAML and h5py. Install `requirements.txt` when running the TabNet portion. Open `notebooks/kick_pipeline.ipynb` in that environment. Traditional experiments need no GPU.

```powershell
# Explicit AN1.3 runs only (full train, stratified 5-fold CV); resumes existing configs.
python scripts/run_qa_ablation.py --batch E0 E2 E8 --cpu 4
# Small feature-file and current-grid checks; no GPU or full-data training.
python -m pytest -q tests/test_feature_io.py tests/test_ablation_artifacts.py
```

`--force` appends reruns without deleting previous rows. The notebook displays saved E5 and E6 results. Local runtime evidence, source hashes and versions are in [`reports/evidence/qa-reduced/`](reports/evidence/qa-reduced/).

Local verification on 13 November 2026: Python 3.13.5, scikit-learn 1.6.1, NumPy 2.2.6, pandas 2.3.1. The cached development notebook completed in **15.5 seconds** in a fresh local kernel, explicitly skipping the pending team batches. The explicit 14-config E0/E2/E8 CV run took **20 minutes 50 seconds** with the four-worker CPU limit.

On 19 November 2026 the development notebook with the E7 table ran in **49.12 seconds** on a fresh local Windows CPU kernel using Python 3.13.5, scikit-learn 1.6.1, NumPy 2.1.3 and pandas 2.2.3. It displayed all seven saved E7 runs and skipped the pending E3/E4/E5 batches.

On 23 November 2026 the development preview completed on Colab CPU in **34.53 seconds** with Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6 and pandas 2.2.3. The preview packaged the local notebook and modules over `5deea65` with four saved CSVs from PR #24 at `1e2f451`. It used `FULL_RUN = False`. The final tag still needs its own Run all check on a fresh runtime.

On 24 November 2026 the notebook completed in **29.70 seconds** on a fresh local CPU kernel after integrating `main` at `fee10bb`. It displayed E3/E4, E7 and the saved TabNet E6 row, and verified the two local TabNet representation files against their manifest. The remaining E6 rows were reported missing.

On 26 November 2026 the notebook completed in **30.30 seconds** on a fresh local CPU kernel and displayed all five E6 rows. The run left the result CSVs and committed confusion-matrix image unchanged. The final tag still requires a fresh Colab Run all check.

For the Colab development check, use a fresh CPU runtime and set the setup cell's
`REF` to the pushed review branch. Keep `FULL_RUN = False` and
`SAVE_E6_ARTIFACTS = False`. Run all and record the branch commit, displayed
library versions, elapsed time and any batches reported missing. Keep the
executed copy as evidence and clear outputs in the PR version.

The following command documents the one-time Dummy run used to produce the
committed result. Its guard preserves existing official results.

```python
from pathlib import Path
from modules.config import load_config
from modules.data_download import fetch_dataset, holdout_split, load_kick
from modules.evaluation import final_eval
from modules.experiment_runner import build_pipeline

results = Path("reports/results")
if any((results / folder / "dummy.csv").exists() for folder in ("E6", "preds")):
    raise FileExistsError("Dummy E6 output already exists; keep the original run.")
cfg = load_config("configs/kick.yaml")
X, y = load_kick(fetch_dataset(cfg["dataset"]))
train_idx, test_idx = holdout_split(y)
dummy = {**cfg["defaults"], "model": "dummy", "model_params": {"strategy": "most_frequent"},
         "high_cardinality_cols": cfg["high_cardinality_cols"]}
final_eval("dummy", build_pipeline(dummy), X.iloc[train_idx], y.iloc[train_idx],
           X.iloc[test_idx], y.iloc[test_idx], threshold=None, results_dir=results)
```

## Project structure

```text
co3117-ml-assignment/
├── README.md
├── requirements.txt        # only what Colab does not ship: pytorch-tabnet==4.1.0
├── configs/                # kick.yaml (pipeline and experiment grids), datasets.yaml (URL + sha256), split_kick.json (test rows)
├── notebooks/
│   └── kick_pipeline.ipynb # submitted notebook; thin, calls functions in modules/
├── modules/                # pipeline code, one owner per file (see docs/GIAO-VIEC.md)
├── features/               # feature files (.npy, .h5) with manifest.json; large files are attached to a GitHub Release
├── reports/
│   ├── report.pdf
│   ├── figures/
│   ├── results/            # one CSV per experiment batch
│   └── evidence/           # meeting minutes, weekly hours, AI usage log
├── tests/                  # smoke tests
└── docs/                   # QUY-UOC.md (agreed rules), GIAO-VIEC.md (task split), huong-dan/ (five guides with history and current checklists; Vietnamese)
```

## Results summary

E0/E2/E8 use CV on the fixed 58,386 training rows. The [AN1.3 notes](reports/notes/an1.3-handoff.md) include the current results and the earlier E2 Random Forest reference. See the [approved defaults](reports/notes/an1.5-defaults-review.md) for the preprocessing settings used by all 22 E5 configurations.

The seven [TabNet E7 runs](reports/results/E7.csv) use one stratified validation split within the training partition (52,547 fit rows and 5,839 validation rows). The selected configuration `b617f97007b9` reaches validation macro F1 0.63356 and ROC-AUC 0.76635. The [final E6 table](reports/results/E6_final.csv) and [confusion matrices](reports/figures/E6_confusion.png) use the shared 14,597-row test set. Random Forest has the highest test macro F1 (0.67064) and ROC-AUC (0.77661) among the five models.

## Links

- Report (PDF): pending review and delivery by the team.
- [Colab notebook](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb)
- [Feature files and manifests on Release `features-v1`](https://github.com/AnhNguyen-06/CO3117-ML-Assignment/releases/tag/features-v1). Download all eight assets into `features/`.

## AI usage statement

AI assistance for implementation and checks is logged in [the AI usage log](reports/evidence/ai-usage-log.md). Report interpretations are written and checked by the responsible members; the final report will include the consolidated disclosure.
