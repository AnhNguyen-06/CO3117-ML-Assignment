# AN1.3 — current local handoff (13/11/2026)

Technical measurements for review; not final report prose or a defaults decision.

- Current reduced pipeline, fixed 58,386 train rows, stratified CV 5 folds, seed 42.
- CPU only, up to four joblib workers, one native BLAS thread; holdout not evaluated.
- Canonical rows retain `1f30d67+dirty`, actual run date, hashes and warnings. Full source hashes/environment are in `reports/evidence/qa-reduced/`.
- Historical E0 rows remain in the CSV. Tables below select only current-grid config hashes.
- Dimensions are separate full-train preprocessing refits; their times are not classifier CV times.
- Fresh Colab verification, reviewer approval and merge remain pending.
- Environment differs from the 07/11 archive (current NumPy 2.2.6/pandas 2.3.1 versus 2.1.3/2.2.3); use current results for the current grid, and do not expect identical LR rounding across those environments.

## E0

| Model | Setting | F1-macro ± fold std | ROC-AUC | CV mean fit (s) | Features | Notes |
|---|---|---|---|---|---|---|
| dummy | most_frequent | 0.46724 ± 0.00001 | 0.50000 | 0.977 | — |  |
| dummy | stratified | 0.49982 ± 0.00442 | 0.49984 | 0.949 | — |  |
| logreg | logreg | 0.65497 ± 0.00437 | 0.76349 | 1.796 | — |  |

Figure: `reports/figures/E0_ablation.png`.

## E2

| Model | Setting | F1-macro ± fold std | ROC-AUC | CV mean fit (s) | Features | Notes |
|---|---|---|---|---|---|---|
| logreg | onehot_min_frequency | 0.65497 ± 0.00437 | 0.76349 | 2.096 | 1254 |  |
| logreg | ordinal | 0.65203 ± 0.00636 | 0.76031 | 10.924 | 144 | 5 ConvergenceWarning |
| logreg | target | 0.65023 ± 0.00546 | 0.76417 | 1.291 | 144 |  |

Figure: `reports/figures/E2_ablation.png`.

## E8

| Model | Setting | F1-macro ± fold std | ROC-AUC | CV mean fit (s) | Features | Notes |
|---|---|---|---|---|---|---|
| logreg | none | 0.65497 ± 0.00437 | 0.76349 | 1.810 | 1254 |  |
| random_forest | none | 0.64890 ± 0.00569 | 0.76034 | 51.514 | 1254 |  |
| logreg | price_ratios | 0.65697 ± 0.00532 | 0.76459 | 2.105 | 1261 |  |
| random_forest | price_ratios | 0.64807 ± 0.00502 | 0.76954 | 55.989 | 1261 |  |
| logreg | group_stats | 0.65548 ± 0.00584 | 0.76347 | 2.211 | 1260 |  |
| random_forest | group_stats | 0.64091 ± 0.00597 | 0.75963 | 54.305 | 1260 |  |
| logreg | price_ratios+group_stats | 0.65711 ± 0.00605 | 0.76459 | 2.537 | 1267 |  |
| random_forest | price_ratios+group_stats | 0.64531 ± 0.00362 | 0.76761 | 53.205 | 1267 |  |

Figure: `reports/figures/E8_ablation.png`.

## Interpretation checklist (Quang Anh writes the report)

- E0: report the majority-class macro-F1 floor; accuracy alone hides the kick-class problem.
- E2: compare one-hot, ordinal and target on LR; retain the ordinal convergence warning. Do not claim small mean gaps prove statistical significance.
- E8: contrast LR/RF per group. A small gain for one model need not justify a shared more complex default.
- Use dimensions and training time alongside F1. Times are local hardware measurements, not Colab benchmarks.

## Historical RF reference for E2

Original full CSV and dimensions: `reports/results/reference/qa-w4-20261107/`. RF ordinal had F1-macro 0.65676 ± 0.00487, AUC 0.76226, compared with RF one-hot v0 F1-macro 0.64890. Those are earlier local validation measurements, not current required E2 runs, not test results and not fresh Colab-certified.

Original W4 work including E9/k-NN/NB remains in the local archive; those experiments are not restored as required work.

## What remains

Thành reviews this delivery. Bảo supplies reviewed E3/E4; Bảo reviews Thành PR #20. Then the group records preprocessing choices and Quang Anh opens the defaults PR. E5 must follow that merge; E6 and real feature exports are later steps. No checklist is marked complete on the strength of this local handoff alone.
