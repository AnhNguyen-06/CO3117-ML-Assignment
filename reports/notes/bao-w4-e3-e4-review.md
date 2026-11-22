# Bảo W4 experiment notes for review

Source: Colab run from branch `bao`, commit `f4074df`, 2026-11-20. E3 and E4 each use 5-fold CV on the 58,386-row training pool. The CSV configs contain the legacy key `feature_selection: null`; it is inert and is normalized only when the current notebook selects the rows. The CSV rows preserve per-run config, hash, timestamp, runner, fit time and fold metrics; the original runtime package-version snapshot was not saved. No test rows were used for either experiment.

## E3: scaling

Without scaling, both Logistic Regression and LinearSVC reached F1-macro 0.46724, compared with about 0.655 after scaling. Standard scaling gave Logistic Regression 0.65524 ± 0.00478 and LinearSVC 0.65501 ± 0.00706; both MinMax ranges produced values within the fold variation of these results. The measurements support scaling for the linear models, while they do not show a meaningful winner among the three scaled options. Keep `standard` as the default to avoid adding a range-specific choice without a measurable benefit.

## E4: PCA

PCA retained 4 components for the 90% target (91.95% observed variance) and 5 for the 95% target (96.02%). Logistic Regression's F1-macro moved from 0.65524 ± 0.00478 without PCA to 0.65212 ± 0.00353 and 0.65143 ± 0.00415; LinearSVC stayed around 0.655 across all settings. Random Forest gained about 0.002 F1-macro with PCA, less than its fold standard deviation, and fit time did not show a consistent reduction. Keep PCA disabled by default because the score changes are small and the simpler pipeline performs at least as well overall.
