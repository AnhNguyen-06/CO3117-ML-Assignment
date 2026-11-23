# AN1.5 — preprocessing decision worksheet (not a freeze)

Status on 23/11/2026: **proposed, pending E3/E4 review and a merged defaults PR**.
Candidate: retain the current v0 preprocessing values.

| Source | Evidence | Proposal / decision still needed |
|---|---|---|
| E1a — Thành | PR #20 on main. Mean 0.65506 ± 0.00485, median 0.65497 ± 0.00437, iterative 0.65519 ± 0.00501. | Keep `numeric_imputer: median`. The best mean gains 0.00022 over median, within one fold std, and median avoids an iterative step. Fit times alone do not favor median (2.004 s versus 1.732 s iterative). |
| E2 — Quang Anh | PR #23 on main. LR one-hot 0.65497 ± 0.00437, ordinal 0.65203 ± 0.00636, target 0.65023 ± 0.00546. Width is 1,254 versus 144 for either alternative. | Keep `high_cardinality_encoder: onehot_min_frequency`, `min_frequency: 10`. One-hot has the highest mean, ordinal warns in all five folds, and target needs target statistics. One-hot costs more columns. Keep the low-cardinality `encoder` as configured. Historical E2 RF is reference only. |
| E3 — Bảo | PR #24 at `1e2f451`. Standard: LR 0.65524 ± 0.00478, LinearSVC 0.65501 ± 0.00706. Both score 0.46724 without scaling. LR MinMax scores 0.65366 and 0.65488. | Keep `scaler: standard`. Scaled options are close, and standard needs no choice of range. |
| E4 — Bảo | PR #24 at `1e2f451`. Numeric PCA retains 4 components at 90% and 5 at 95%. LR no PCA/90%/95%: 0.65524/0.65212/0.65143, fit 2.560/2.258/2.259 s. RF: 0.64890/0.65085/0.65091, fit 146.207/137.805/146.046 s. LinearSVC stays near 0.655. | Keep `pca_variance: null`. PCA reduces numeric dimensions and speeds some runs, but the RF gain is within a fold std while LR scores highest without PCA. A shared default without this extra step is defensible. |
| E8 — Quang Anh | PR #23 on main. Adding both groups moves LR 0.65497 → 0.65711 and RF 0.64890 → 0.64531. LR gains 13 columns and fit goes from 1.810 to 2.537 s. | Keep `engineered_features: []`. The shared pipeline avoids extra fit work and the observed RF drop for a small LR gain. |

E3/E4 retain Bảo's original CSV metadata from `f4074df`. The legacy null
feature-selection key denotes a passthrough step. Compatibility matching
can identify those rows without changing the recorded config or hash. Review of
PR #24 and confirmation of the final defaults remain separate steps.

The other v0 settings stay as recorded in `configs/kick.yaml` because these
ablations do not compare them. This includes MMR cleaning, sparse-column
retention, missing indicators and categorical imputation.

Use only training CV to decide these values. The one-fold-std rule is the
group's selection heuristic. Thành reviews the separate defaults PR and runs
the full 22-config E5 grid after it merges. Changing preprocessing afterwards
requires repeating E5. This worksheet does not change `configs/kick.yaml`.
