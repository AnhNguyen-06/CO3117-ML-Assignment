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
