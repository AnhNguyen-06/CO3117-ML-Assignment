# CO3117 Machine Learning — Course Assignment (Group 9, Class CC02)

- **Course:** Machine Learning (`CO3117`) — Semester 1, Academic Year 2026–2027 (HK261)
- **Institution:** Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (VNU-HCM)
- **Lecturer:** Trương Vĩnh Lân (`lantv@hcmut.edu.vn`)
- **Topic:** Task 1 (Tabular Data) — Predicting Auction Vehicle "Kicks" (`IsBadBuy`): Configurable Traditional ML Pipeline vs. TabNet Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb)

---

## Team Members

| Full Name | Student ID | Email | Contribution | Main Responsibilities |
| :--- | :---: | :--- | :---: | :--- |
| **Nguyễn Văn Quang Anh** (Leader) | 2452073 | `anh.nguyennvwanganh@hcmut.edu.vn` | 100% | Repository & Colab reproducibility, experiment runner & evaluation, encoding (`E2`), statistical feature engineering (`E8`), final test aggregation (`E6`), feature release (`features-v1`) |
| **Cao Đức Thành** | 2453164 | `thanh.caothanh4225@hcmut.edu.vn` | 100% | Exploratory Data Analysis (EDA), data cleaning & missing-value experiments (`E1a`, `E1b`), hyperparameter tuning (`E5`) & `E6` for LR / LinearSVC / RF, team coordination, LMS tracking & submission |
| **Nguyễn Ngô Bảo** | 2452132 | `bao.nguyenngo19@hcmut.edu.vn` | 100% | Feature scaling (`E3`), PCA dimensionality reduction (`E4`), TabNet deep learning pipeline (`E7`), report compilation & final PDF |

*(Note: Former member Phạm Tuấn Anh withdrew on 6 November 2026 after building the initial experiment infrastructure in Weeks 1–3; all remaining deliverables were completed equally by the three active members above.)*

---

## Assignment Objectives

1. **Exploratory Data Analysis (EDA):** Analyze class imbalance, explicit & disguised missing values (sentinel MMR prices $\le \$1$), informative missingness (`WheelType`), feature correlations, and high-cardinality categorical attributes strictly on the training split.
2. **Configurable Traditional ML Pipeline:** Build a modular, YAML-driven `scikit-learn` pipeline (`configs/kick.yaml`) supporting configurable cleaning, imputation, categorical encoding, statistical feature engineering, feature scaling (`StandardScaler`, `MinMaxScaler` with configurable `feature_range`), dimensionality reduction (`PCA` at 90% / 95% variance), and classifiers (`LogisticRegression`, `LinearSVC`, `RandomForestClassifier`), evaluated with leakage-free 5-fold stratified CV.
3. **Deep Learning Comparison (Bonus):** Implement an independent end-to-end **TabNet** pipeline (`pytorch-tabnet==4.1.0`) with learned entity embeddings and sparse sequential attention, and benchmark it directly against the tuned traditional models on the identical held-out test set.

---

## Dataset

- **Name:** Carvana *Don't Get Kicked* (`kick`) — [OpenML Dataset ID 41162](https://www.openml.org/d/41162) (CC0 Public Domain)
- **Public Download URL (Parquet):** https://data.openml.org/datasets/0004/41162/dataset_41162.pq
- **SHA-256 Checksum:** `0cc49df3b51fbf8ad91f99d554304c3e50b82e03ce2e5d929094894a6fd9e310`
- **Dimensions:** 72,983 rows × 32 raw features (14 numerical, 18 categorical), binary target `IsBadBuy` (12.30% positive)
- **Fixed Stratified Holdout Split (`seed=2026`):** 58,386 training rows (80%) / 14,597 held-out test rows (20%, 1,795 kicks), frozen in [`configs/split_kick.json`](configs/split_kick.json)

---

## Final Results Summary (Experiment E6 — Holdout Test Set, $n = 14{,}597$)

All five models were evaluated **once** on the identical held-out test split at default decision thresholds. The four traditional models (Dummy, Logistic Regression, LinearSVC, and Random Forest) share the frozen 1,254-feature preprocessing defaults (`median` imputation, `constant_missing`, `onehot_min_frequency` with `min_frequency=10`, `StandardScaler`, no PCA, no extra engineered features), whereas TabNet uses its independent `TabNetPreprocessor` (40 input columns with learned entity embeddings). Source: [`reports/results/E6_final.csv`](reports/results/E6_final.csv).

| Model | Accuracy | Precision (Kick) | Recall (Kick) | F1 (Kick) | **F1-macro** | **ROC-AUC** | Avg Precision | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | 0.8770 | 0.0000 | 0.0000 | 0.0000 | 0.4672 | 0.5000 | 0.1230 | 2.55 |
| Logistic Regression (`C=10`) | 0.8967 | 0.7428 | 0.2446 | 0.3680 | 0.6559 | 0.7642 | 0.4501 | 2.70 |
| LinearSVC (`C=0.1`) | **0.8976** | **0.7451** | 0.2540 | 0.3789 | 0.6615 | 0.7651 | 0.4538 | **1.51** |
| **Random Forest (`balanced_subsample`)** | 0.8437 | 0.3905 | **0.4830** | **0.4319** | **0.6706** | **0.7766** | **0.4796** | 6.35 |
| TabNet (Deep Learning, `weights=0`) | 0.8971 | 0.7438 | 0.2490 | 0.3731 | 0.6585 | 0.7366 | 0.4112 | 138.35 |

- **Best overall model:** Tuned **Random Forest** (`max_depth=None`, `min_samples_leaf=5`, `class_weight=balanced_subsample`) leads on F1-macro (`0.6706`), ROC-AUC (`0.7766`), Average Precision (`0.4796`), and Kick Recall (`0.4830`), catching 867 of 1,795 kicks.
- **Traditional vs. Deep Learning:** TabNet reaches competitive default-threshold F1-macro (`0.6585`) but lower ROC-AUC (`0.7366`) at ~22× higher CPU training time than Random Forest and ~92× higher than LinearSVC.

---

## Execution Guidelines

### 1. Google Colab (Recommended)

1. Open [`notebooks/kick_pipeline.ipynb`](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb) in Google Colab (public repository — no `GH_TOKEN` secret or Google Drive mounting is required; CPU runtime is sufficient).
2. Click **`Runtime -> Run all`**.
3. The notebook automatically:
   - Clones/imports the project `modules/` and installs extra dependencies from [`requirements.txt`](requirements.txt) (`pytorch-tabnet==4.1.0`).
   - Downloads the public OpenML parquet dataset directly into the Colab environment and verifies its SHA-256 checksum.
   - Runs in fast reproducible mode (`FULL_RUN = False`, ~30–40 seconds on CPU) to verify all saved experiment CSVs (`E0`–`E8`), render EDA/ablation/confusion-matrix figures, and display the final `E6` comparison. Set `FULL_RUN = True` to re-execute full CV grids from scratch.

### 2. Local CPU Environment

Requires Python 3.10+ with `numpy`, `pandas`, `scikit-learn>=1.4`, `scipy`, `matplotlib`, `pyarrow`, `pyyaml`, `h5py`, and `requirements.txt` (`pytorch-tabnet==4.1.0` for TabNet).

```bash
# Install extra dependency for TabNet
pip install -r requirements.txt

# Run smoke & artifact verification tests
python -m pytest -q tests/test_feature_io.py tests/test_ablation_artifacts.py

# Optional: re-run E0/E2/E8 5-fold CV batches locally
python scripts/run_qa_ablation.py --batch E0 E2 E8 --cpu 4
```

<details>
<summary><strong>Verification History (Local &amp; Colab CPU)</strong></summary>

- **29–30 Nov 2026 (Google Colab CPU, Python 3.13.18, scikit-learn 1.6.1, PyTorch 2.14.1+cpu, `FULL_RUN = False`):** Fresh anonymous `Runtime -> Run all` on public tags `v1.1`, `v1.2`, and `v1.3` passed all 18/18 code cells with 0 errors and rendered all 15 embedded figures. The final submission tag **`v1.4`** preserves the exact verified pipeline, results, and `report.pdf` while removing unused template/empty evidence files and regenerating three train-only EDA CSVs (`n = 58,386`), executed end-to-end on anonymous Colab (`Runtime -> Run all`) for the final `.zip` submission.
- **26 Nov 2026 (Local Windows CPU, `FULL_RUN = False`):** Completed in **30.30 s**, verified all five `E6` rows and saved predictions against `configs/split_kick.json`.
- **23 Nov 2026 (Google Colab CPU development preview, Python 3.13.18, scikit-learn 1.6.1, `FULL_RUN = False`):** Completed in **34.53 s** on a preview snapshot over `5deea65` with four saved CSVs from PR #24 (`1e2f451`).
- Additional runtime logs and artifact hashes are archived in [`reports/evidence/qa-reduced/`](reports/evidence/qa-reduced/).

</details>

---

## Project Structure

```text
co3117-ml-assignment/
├── README.md                    # Project overview, team details, execution guide, and results
├── requirements.txt             # Extra package not pre-installed on Colab (pytorch-tabnet==4.1.0)
├── configs/
│   ├── datasets.yaml            # Public OpenML dataset URL and SHA-256 checksum
│   ├── kick.yaml                # Declarative pipeline defaults and E0–E8 experiment grids
│   └── split_kick.json          # Frozen 80/20 stratified train/test split indices (seed=2026)
├── notebooks/
│   └── kick_pipeline.ipynb      # Main Google Colab front-end notebook (Runtime -> Run all)
├── modules/                     # Modular Python pipeline (cleaning, EDA, encoding, scaling/PCA, models, TabNet, plotting)
├── features/                    # Feature manifests (.json) and exported feature files (.npy / .h5)
├── reports/
│   ├── report.pdf               # Final PDF report
│   ├── figures/                 # High-resolution report figures (EDA, E0–E8, E6 confusion & importances)
│   ├── results/                 # Experiment CSV outputs (E0–E8, E6_final.csv, held-out predictions)
│   └── evidence/                # Collaboration summary, team review call photo, QA logs, and AI usage log
├── tests/                       # Unit & smoke tests for pipeline stages and saved artifacts
└── docs/                        # Frozen 10 Nov 2026 planning archive (QUY-UOC.md, GIAO-VIEC.md, initial checklists)
```

---

## Links & Deliverables

- **PDF Report:** [`reports/report.pdf`](reports/report.pdf)
- **Google Colab Notebook:** [Open `kick_pipeline.ipynb` in Colab](https://colab.research.google.com/github/AnhNguyen-06/CO3117-ML-Assignment/blob/main/notebooks/kick_pipeline.ipynb)
- **Extracted Feature Files (`.npy` / `.h5` + manifests):** [GitHub Release `features-v1`](https://github.com/AnhNguyen-06/CO3117-ML-Assignment/releases/tag/features-v1)
- **Teamwork & Collaboration Evidence:** [`reports/evidence/collaboration.md`](reports/evidence/collaboration.md) · [`reports/evidence/meetings/`](reports/evidence/meetings/) · [GitHub Pull Requests](https://github.com/AnhNguyen-06/CO3117-ML-Assignment/pulls?q=is%3Apr)

---

## AI Usage Statement

In accordance with CO3117 course guidelines, generative AI tools (Claude, Codex, Gemini) were used for repository scaffolding, modular pipeline implementation support, unit testing, experiment verification scripts, syntax debugging, and LaTeX formatting checks. Every experimental decision, dataset inspection, cross-validation execution, pull request review, and scientific interpretation was independently verified by the team. The full timestamped log is maintained in [`reports/evidence/ai-usage-log.md`](reports/evidence/ai-usage-log.md).
