# AN2.2 — source facts for report sections 3 and 4.2

Technical notes for Quang Anh to write the report, not a completed report narrative.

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

## Values to cite when drafting sections 3 and 4.2

- **Section 3.** The fixed split contains 58,386 train and 14,597 test rows. Five-fold CV applies to E0/E1a/E2/E8 on the train partition. TabNet E7 uses its own stratified 90/10 train/validation split inside that same train partition (52,547 / 5,839). The shared holdout is reserved for E6.
- **E0 baseline.** Dummy `most_frequent` has macro F1 0.46724 and zero recall for kick. Logistic regression reaches 0.65497 ± 0.00437. Use E0 to establish a baseline before comparing encoders and feature groups.
- **E2 encoding.** LR one-hot reaches macro F1 0.65497 ± 0.00437 with 1,254 columns. Ordinal reaches 0.65203 ± 0.00636 with 144 columns and convergence warnings in all five folds. Target reaches 0.65023 ± 0.00546 with 144 columns and ROC-AUC 0.76417. Compare the dimensionality and fit-time trade-offs alongside the primary macro F1 metric. Source: `reports/results/diagnostics/E2_summary.csv`.
- **E8 feature groups.** Both groups raise LR mean macro F1 by 0.00214 (0.65497 → 0.65711), with 13 extra columns and a higher mean fit time (1.810 → 2.537 s). RF with both groups falls by 0.00359 (0.64890 → 0.64531). For RF, price ratios alone raise ROC-AUC (0.76034 → 0.76954) while mean macro F1 falls slightly (0.64890 → 0.64807). Source: `reports/results/diagnostics/E8_summary.csv`.

These are inputs for the author's interpretation. Report the small score differences alongside the fold standard deviations and leave the final default choice to the group review after E3/E4.

## Outline for sections 5 and 7

- **Section 5.** Compare the five models on the shared 14,597-row holdout. Use the saved default predictions and score columns. Report accuracy, kick precision/recall/F1, macro F1, ROC-AUC, average precision and fit time. The four confusion matrices use the same class order (0, 1). Explain which error counts matter for distinguishing kick vehicles.
- **TabNet candidate row.** PR #24 at `1e2f451` supplies default-threshold macro F1 **0.6585364555**, ROC-AUC **0.7365680589** and fit time **138.353 s** from `reports/results/E6/tabnet.csv`. These are reviewed preview values pending integration. Dummy, LR, LinearSVC and RF results are still needed for the comparison. Keep E7 validation figures in the training discussion.
- **Section 7.** Once the comparison is complete, discuss the ranking and the trade-off between missed kicks and false alarms. Document one fixed holdout and one seed, the reduced search grids, and TabNet's single validation split. Distinguish CV fold std from holdout uncertainty and document fit times with their runtime context.
