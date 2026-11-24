# AN2.2 and AN3.5 — report notes for sections 3, 4.2 and 7

Draft outline, tables and evidence for Quang Anh to use when writing sections 3, 4.2 and 7.

## Section 3 — Experimental protocol

```mermaid
flowchart LR
    A[Fixed training rows] --> B[5 stratified folds]
    B --> C[Clean each fold]
    C --> D[Fit FeatureBuilder on fold train]
    D --> E[ColumnTransformer]
    E --> F[Fit LR or RF on fold train]
    F --> G[Score fold validation]
```

- `configs/split_kick.json`: fixed 20% holdout, seed 2026, 58,386 train rows. No holdout-based selection in these experiments.
- `configs/kick.yaml`: CV 5 folds, shuffle seed 42; ranking metric F1-macro. Record accuracy, kick precision/recall/F1, ROC-AUC and average precision as well.
- Current pipeline: `clean → features → prep → model`. Numeric branch: imputer → scaler → optional PCA. Categorical branches: imputer → encoder, with a separate encoder for high-cardinality columns.
- E2: change high-cardinality encoder only (one-hot minimum frequency 10, ordinal, target) with LR. Low-cardinality one-hot remains unchanged. Target encoding uses internal cross-fitting on training data.
- E8: `[]`, `[price_ratios]`, `[group_stats]`, `[price_ratios, group_stats]` × LR/RF. Group statistics are fitted inside each CV training fold; validation rows do not update them. `usage` remains disabled.
- Dimensions in diagnostics are from a separate full-train preprocessing refit; they are not fold means. `fit_time_s` in runner CSV is the mean CV training time, including preprocessing and classifier, excluding scoring.
- Fold standard deviation is descriptive uncertainty across the fixed folds; it is neither a test-set bootstrap CI nor a significance test. The group's one-std tie rule is a practical choice rule.
- Current factual measurements: `an1.3-handoff.md`. Explain convergence warnings rather than labeling every fitted model converged.
- To write: justify encoder and feature choices using the measured tradeoffs; distinguish LR conclusions from reference RF conclusions. Do not infer causality from feature ablation.
- Later E6: choose configurations using E5 on frozen preprocessing, refit on train, then evaluate heldout once per model. This step is not executed by the development notebook.

| Stage | Data used | Decision or output |
|---|---|---|
| Fixed stratified holdout, seed 2026 | 72,983 records split into 58,386 train and 14,597 test | Reuse the saved test indices for every final model. The test set has 1,795 positive cases. |
| Traditional preprocessing and model selection | Five stratified folds on train, seed 42 | Fit imputers, encoders, scaling, optional PCA and group statistics on the training fold. Transform its validation fold with those fitted objects. Choose preprocessing from the ablations and model parameters from E5 using macro F1. |
| TabNet selection | 52,547 fit rows and 5,839 validation rows within train | Use the internal validation split for TabNet selection and early stopping. Log the validation scores in E7. |
| E6 final evaluation | Fixed 14,597-row test set | Refit traditional models on full train using the selected configuration. Compare saved predictions on the same test rows for Dummy, LR, LinearSVC, RF and TabNet. |

[Datasets manifest](../../configs/datasets.yaml) · [Pipeline and grids](../../configs/kick.yaml) · [Holdout manifest](../../configs/split_kick.json) · [E7 validation results](../results/E7.csv)

## Section 4.2 — Categorical encoding and engineered features

- **E0 reference.** Dummy `most_frequent` has macro F1 0.46724 and zero recall for kick. Logistic regression reaches 0.65497 ± 0.00437.
- **E2 intervention.** Change only the encoder for `Model`, `SubModel`, `VNZIP1`, `Trim` and `BYRNO`. Keep the same classifier and low-cardinality encoding for all three runs.

| E2 encoder with LR | CV macro F1 ± fold std | CV ROC-AUC | Columns | Mean fold fit (s) |
|---|---:|---:|---:|---:|
| One-hot, min. frequency 10 | 0.65497 ± 0.00437 | 0.76349 | 1,254 | 2.096 |
| Ordinal | 0.65203 ± 0.00636 | 0.76031 | 144 | 10.924 |
| Target | 0.65023 ± 0.00546 | 0.76417 | 144 | 1.291 |

- **E2 interpretation prompts.** One-hot leads on macro F1. Target saves 1,110 columns, takes less fit time and has a slightly higher ROC-AUC. Ordinal produced five convergence warnings. Use the historical RF E2 runs only as a separately labeled reference.
- **E8 intervention.** `price_ratios` adds seven price-based ratios and differences. `group_stats` adds six features using cost and mileage statistics fitted on the training fold. Small or unseen `Model` groups fall back to `Make`, then to the training fold's global statistics.

| E8 groups | LR CV macro F1 ± fold std | RF CV macro F1 ± fold std | Columns |
|---|---:|---:|---:|
| None | 0.65497 ± 0.00437 | 0.64890 ± 0.00569 | 1,254 |
| Price ratios | 0.65697 ± 0.00532 | 0.64807 ± 0.00502 | 1,261 |
| Group statistics | 0.65548 ± 0.00584 | 0.64091 ± 0.00597 | 1,260 |
| Both | 0.65711 ± 0.00605 | 0.64531 ± 0.00362 | 1,267 |

- **E8 interpretation prompts.** Adding both groups raises LR macro F1 by 0.00214, adds 13 columns and increases mean fit time from 1.810 to 2.537 s. RF macro F1 falls by 0.00359. Price ratios alone raise RF ROC-AUC from 0.76034 to 0.76954, while macro F1 falls slightly. Explain the model and metric trade-offs before justifying a shared default.
- **Captions.** Label the charts as stratified five-fold CV on the fixed training partition. Error bars denote fold standard deviation. State that column counts come from a separate preprocessing fit on all training rows and times are CPU mean fold fit, including preprocessing and model fitting.

[E2 diagnostics](../results/diagnostics/E2_summary.csv) · [E8 diagnostics](../results/diagnostics/E8_summary.csv) · [E2 figure](../figures/E2_ablation.png) · [E8 figure](../figures/E8_ablation.png)

## Section 5 — Pending final E6 inputs

- **Section 5.** Compare the five models on the shared 14,597-row holdout. Use the saved default predictions and score columns. Report accuracy, kick precision/recall/F1, macro F1, ROC-AUC, average precision and fit time. The four confusion matrices use the same class order (0, 1). Explain which error counts matter for distinguishing kick vehicles.
- **TabNet test row from PR #24, merged at `fee10bb`.** Accuracy **0.897102**, kick precision **0.743760**, kick recall **0.249025**, macro F1 **0.658536**, ROC-AUC **0.736568** and fit time **138.353 s**. Kick F1 **0.373122** and average precision **0.411211** are derived from saved predictions. At the default threshold the confusion counts are TN **12,648**, FP **154**, FN **1,348**, TP **447**. Dummy, LR, LinearSVC and RF results are still needed for the comparison. Keep the E7 validation figures in the training discussion.

[TabNet E6 metrics](../results/E6/tabnet.csv) · [TabNet test predictions](../results/preds/tabnet.csv)
## Section 7 — Limitations and discussion

| Point to discuss | Evidence and implication | Follow-up to propose |
|---|---|---|
| Dependence on the split and seed | One fixed holdout and one seed per selection procedure. The variation across CV folds describes this partitioning scheme. | Repeat with additional seeds or evaluate on a later auction period to check ranking stability. |
| Search coverage | E5 tests 22 configurations across LR, LinearSVC and RF. TabNet uses one internal validation split. | Compare wider searches with explicit compute budgets and additional validation splits. |
| Class imbalance and error costs | Kick is the minority class (1,795 of 14,597 test rows). Accuracy alone can hide missed kicks. | Use E6 kick recall, precision and confusion counts to discuss false negatives and false positives. Requires final E6. |
| Timing and generalizability | The reported E2/E8 fit times describe the recorded CPU environment. The evaluation comes from one source dataset. | Record runtime and versions, and validate on another time period or data source before generalizing. |

After E6, reconcile this discussion with the final model ranking and confusion matrices. Keep the five-fold CV spread separate from uncertainty estimated on the held-out predictions.
