# CO3117 Machine Learning — Course Assignment (Group 9, class CC02)

Course: Machine Learning (CO3117) · Semester 1, academic year 2026–2027 (HK261)
Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (VNU-HCM)
Instructor: Trương Vĩnh Lân (lantv@hcmut.edu.vn) · Lecturer in charge: Lê Thành Sách (ltsach@hcmut.edu.vn)

> Work in progress. Sections marked TODO are completed during the project; the submitted version is the tag `v1.0`.

Team rules: [docs/QUY-UOC.md](docs/QUY-UOC.md). Task split and schedule (10–17 November 2026):
[docs/GIAO-VIEC.md](docs/GIAO-VIEC.md). Work on branches through reviewed PRs;
preprocessing is frozen before E5. The 25 November deadline is internal,
pending confirmation of the official LMS deadline.

## Team

| Full name | Student ID | Email | Role |
|---|---|---|---|
| TODO (Thành) | TODO | TODO | EDA; cleaning and missing values (E1a, E1b); Logistic Regression, linear SVM and Random Forest (E5); meeting minutes and submission |
| TODO (Quang Anh) | TODO | TODO | Repository, notebook and reproducibility; experiment runner and evaluation; encoding and statistical features (E2, E8); final comparison on the test set; feature files |
| TODO (Bảo) | TODO | TODO | TabNet deep learning pipeline (E7); scaling and PCA (E3, E4); report lead |

## Objectives

Task 1 (tabular data). Predict whether a used car bought at auction is a "kick" (target `IsBadBuy`), with a traditional machine learning pipeline in which every stage is configurable (EDA, preprocessing, feature extraction and selection, training, evaluation), then compare it with a deep learning pipeline built on TabNet.

## Dataset

- "Don't Get Kicked" (kick), OpenML dataset 41162, licence CC0: https://www.openml.org/d/41162
- Download (parquet): https://data.openml.org/datasets/0004/41162/dataset_41162.pq
- SHA-256: `0cc49df3b51fbf8ad91f99d554304c3e50b82e03ce2e5d929094894a6fd9e310`
- 72,983 rows, 32 features (14 numeric, 18 categorical), binary target `IsBadBuy` (12.3% positive)

## How to run

Open [the notebook on Colab](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb), then select Runtime → Run all. Until the repo is public, members need a Colab secret named `GH_TOKEN` with read access. During PR review, select the PR branch in Colab and set notebook `REF` to that branch. The submitted tag will be recorded after final verification.

The notebook downloads and verifies the public parquet (no Google Drive). With `FULL_RUN = False`, it reads saved CSVs and renders EDA/ablation figures; missing or incompatible batches are reported and skipped, **never trained implicitly**. This development notebook does not evaluate the heldout test set. E5 requires frozen, reviewed preprocessing; E6 will be integrated after E5.

On a local CPU machine, from the repository root, use an environment with NumPy, pandas, scikit-learn ≥1.4, SciPy, Matplotlib, PyArrow, PyYAML and h5py. Install `requirements.txt` when running the TabNet portion. Open `notebooks/kick_pipeline.ipynb` in that environment. Traditional experiments need no GPU.

```powershell
# Explicit AN1.3 runs only (full train, stratified 5-fold CV); resumes existing configs.
python scripts/run_qa_ablation.py --batch E0 E2 E8 --cpu 4
# Small feature-file and current-grid checks; no GPU or full-data training.
python -m pytest -q tests/test_feature_io.py tests/test_ablation_artifacts.py
```

`--force` appends reruns without deleting previous rows. Do not rerun E5 or E6 to display results. Current local runtime evidence, source hashes and versions are in [`reports/evidence/qa-reduced/`](reports/evidence/qa-reduced/). Fresh Colab verification and final end-to-end runtime remain pending; local checks do not certify Colab.

Local verification on 13 November 2026: Python 3.13.5, scikit-learn 1.6.1, NumPy 2.2.6, pandas 2.3.1. The cached development notebook completed in **15.5 seconds** in a fresh local kernel, explicitly skipping the pending team batches. The explicit 14-config E0/E2/E8 CV run took **20 minutes 50 seconds** with the four-worker CPU limit; these are local measurements, not final submission or Colab runtimes.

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

E0/E2/E8 are the Quang Anh preprocessing handoff, evaluated on the fixed 58,386 training rows only. The technical handoff is in [the AN1.3 notes](reports/notes/an1.3-handoff.md). It separates current required results from the earlier E2 Random Forest reference runs; none of these are heldout test metrics. Final defaults and E6 comparison remain pending group review and the other preprocessing batches.

## Links

- Report (PDF): pending review and delivery by the team.
- [Colab notebook](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb)
- Feature files: planned Release `features-v1`; not published until final preprocessing is frozen.

## AI usage statement

AI assistance for implementation and checks is logged in [the AI usage log](reports/evidence/ai-usage-log.md). Report interpretations are written and checked by the responsible members; the final report will include the consolidated disclosure.
