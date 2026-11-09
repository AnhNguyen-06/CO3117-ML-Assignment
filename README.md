# CO3117 Machine Learning — Course Assignment (Group 9, class CC02)

Course: Machine Learning (CO3117) · Semester 1, academic year 2026–2027 (HK261)
Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (VNU-HCM)
Instructor: Trương Vĩnh Lân (lantv@hcmut.edu.vn) · Lecturer in charge: Lê Thành Sách (ltsach@hcmut.edu.vn)

> Work in progress. Sections marked TODO are completed during the project; the submitted version is the tag `v1.0`.

Team rules: [docs/QUY-UOC.md](docs/QUY-UOC.md). The reduced task split in
[docs/GIAO-VIEC.md](docs/GIAO-VIEC.md) is awaiting Thành's detailed revision and
review before merging into `main`. Work on branches through reviewed PRs;
preprocessing must be frozen before E5. The proposed 25 November deadline is internal,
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

TODO: Open in Colab link, then Runtime → Run all. The notebook downloads the data from the public link above (no Google Drive), installs `requirements.txt`, and by default (`FULL_RUN = False`) loads the experiment results already in `reports/results/` and refits only the best configuration of each model. Expected runtime and tested library versions are recorded here before submission.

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
└── docs/                   # QUY-UOC.md (agreed rules), GIAO-VIEC.md (task split, Vietnamese)
```

## Results summary

TODO

## Links

- Report (PDF): TODO
- Colab notebook: TODO
- Feature files (GitHub Release): TODO

## AI usage statement

TODO. Every use of an AI tool is logged in `reports/evidence/ai-usage-log.md`; the final statement is a section of the report.
