# Section 4.4 Draft: Hyperparameter Tuning of Traditional Models (Experiment E5) & Interpretability (E6)

> **Author:** Cao Đức Thành (`TH2.1`, `TH3.1`, `TH3.2`, `TH3.3`)  
> **Target Section:** Section 4.4 of Course Report (and interpretability notes supporting Section 5)  
> **Source Commit:** `e775adf` (frozen preprocessing defaults confirmed after PR #25)  
> **Protocol:** Stratified 5-fold CV (`seed=42`) strictly on the 58,386 training rows; holdout test set (`14,597` rows) evaluated **once** per winning model in E6.  
> **Uncertainty Note:** E5 reports fold standard deviation across 5 CV folds; E6 reports 95% paired bootstrap confidence intervals (`n_bootstraps=1,000`) on the held-out test set.

---

## 4.4. Hyperparameter Tuning on Frozen Preprocessing (Experiment E5)

Following Milestone M1a, the shared preprocessing pipeline was frozen to the validated defaults (`zero_price_as_missing=true`, `drop_sparse=false`, `engineered_features=[]`, `numeric_imputer=median`, `scaler=standard`, `pca_variance=null`, `categorical_missing=constant_missing`, `encoder=onehot_min_frequency` and `high_cardinality_encoder=onehot_min_frequency` with `min_frequency=10`, producing 1,254 encoded features). Experiment **E5** exhaustively evaluates **22 configurations** (**110 cross-validation fits**) across three traditional model families—Logistic Regression (8), LinearSVC (6), and Random Forest (8)—using F1-macro as the primary selection metric.

### 4.4.1. Logistic Regression (`E5-logreg`, 8 configurations)

Source: `reports/results/E5-logreg.csv` · Figure: `reports/figures/E5-logreg.png`.

| `C` | `class_weight` | F1-Macro (CV mean ± std) | Accuracy | Precision (Kick) | Recall (Kick) | F1 (Kick) | ROC-AUC (CV mean ± std) | Avg Precision | Mean Fold Fit (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | `None` | 0.63777 ± 0.00532 | 0.89561 | 0.77886 | 0.21111 | 0.33216 | 0.76734 ± 0.00985 | 0.44805 | 0.870 |
| 0.01 | `balanced` | 0.61095 ± 0.00275 | 0.74831 | 0.27248 | 0.62651 | 0.37978 | 0.77060 ± 0.00917 | 0.44387 | 0.947 |
| 0.1 | `None` | 0.65339 ± 0.00458 | 0.89696 | 0.75764 | 0.23855 | 0.36283 | 0.76894 ± 0.00934 | 0.45456 | 1.120 |
| 0.1 | `balanced` | 0.60862 ± 0.00447 | 0.74559 | 0.26981 | 0.62610 | 0.37710 | 0.76890 ± 0.00898 | 0.44449 | 1.479 |
| 1 | `None` | 0.65497 ± 0.00437 | 0.89658 | 0.74370 | 0.24300 | 0.36625 | 0.76349 ± 0.00942 | 0.44934 | 1.643 |
| 1 | `balanced` | 0.60215 ± 0.00451 | 0.73829 | 0.26254 | 0.62317 | 0.36942 | 0.76103 ± 0.00879 | 0.43629 | 1.371 |
| **10** | **`None`** | **0.65602 ± 0.00514** | **0.89602** | **0.72808** | **0.24690** | **0.36870** | **0.75730 ± 0.00922** | **0.44198** | **1.198** |
| 10 | `balanced` | 0.59866 ± 0.00413 | 0.73492 | 0.25865 | 0.61885 | 0.36481 | 0.75507 ± 0.00913 | 0.42931 | 1.635 |

**Interpretation (Logistic Regression):**
1. With `class_weight=None`, increasing $C$ from $0.01$ to $10$ monotonically raises CV F1-macro from $0.63777 \pm 0.00532$ to **$0.65602 \pm 0.00514$** (selected winner, hash `3ea13c0f4fd0`), as weaker $L_2$ regularization lets rare one-hot categories push true kicks above the $0.5$ probability threshold (kick recall rises from $0.211$ to $0.247$).
2. Notably, within the `class_weight=None` group, stronger regularization ($C=0.1$) achieves higher threshold-free ranking quality ($\text{ROC-AUC} = 0.76894$, and the grid-best $\text{AP} = 0.45456$) than $C=10$ ($\text{ROC-AUC} = 0.75730$), indicating mild coefficient overfitting across the 1,254 sparse columns when $C$ becomes large, even though F1-macro at the default threshold peaks at $C=10$. (Across the full 8-configuration grid, `C=0.01, class_weight="balanced"` reaches the highest overall $\text{ROC-AUC} = 0.77060$, whereas `class_weight=None` leads in both AP and F1-macro.)
3. Enabling `class_weight="balanced"` consistently degrades F1-macro by $0.045–0.057$ across all $C$ values ($0.59866–0.61095$). Although kick recall triples to $\approx 0.62$, the severe $1:7.13$ imbalance causes kick precision to drop from $\sim 0.74$ to $\sim 0.26$, pulling overall accuracy down from $0.896$ to $0.735–0.748$ and lowering the majority-class F1 enough to reduce F1-macro.
4. All 8 configurations converged cleanly with zero `ConvergenceWarning` in $0.87–1.64\text{ s}$ per fold.

---

### 4.4.2. LinearSVC (`E5-linear_svm`, 6 configurations)

Source: `reports/results/E5-linear_svm.csv` · Figure: `reports/figures/E5-linear_svm.png`.

| `C` | `class_weight` | F1-Macro (CV mean ± std) | Accuracy | Precision (Kick) | Recall (Kick) | F1 (Kick) | ROC-AUC (CV mean ± std) | Avg Precision | Mean Fold Fit (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | `None` | 0.65535 ± 0.00658 | 0.89540 | 0.71663 | 0.24732 | 0.36772 | 0.76606 ± 0.00973 | 0.45143 | 0.805 |
| 0.01 | `balanced` | 0.61237 ± 0.00525 | 0.75164 | 0.27424 | 0.61886 | 0.38004 | 0.76862 ± 0.00907 | 0.44102 | 0.783 |
| **0.1** | **`None`** | **0.65597 ± 0.00689** | **0.89612** | **0.73015** | **0.24648** | **0.36853** | **0.75956 ± 0.00926** | **0.44476** | **1.479** |
| 0.1 | `balanced` | 0.60521 ± 0.00501 | 0.74372 | 0.26597 | 0.61537 | 0.37138 | 0.76109 ± 0.00894 | 0.43104 | 1.401 |
| 1 | `None` | 0.65501 ± 0.00706 | 0.89576 | 0.72518 | 0.24551 | 0.36681 | 0.75484 ± 0.00895 | 0.44007 | 2.652 |
| 1 | `balanced` | 0.60247 ± 0.00455 | 0.74122 | 0.26282 | 0.61147 | 0.36761 | 0.75544 ± 0.00879 | 0.42290 | 2.805 |

**Interpretation (LinearSVC):**
1. With `class_weight=None`, LinearSVC is remarkably insensitive to $C \in \{0.01, 0.1, 1\}$ on F1-macro ($0.65535$, **$0.65597 \pm 0.00689$**, and $0.65501$—all within $0.001$ of each other). The peak configuration is **`C=0.1, class_weight=None`** (hash `bbab487528a3`), essentially tying Logistic Regression's CV F1-macro ($0.65602$).
2. Mirroring Logistic Regression, within the `class_weight=None` group, tighter regularization ($C=0.01$) yields better continuous-margin ranking ($\text{ROC-AUC} = 0.76606$, and the grid-best $\text{AP} = 0.45143$) and faster convergence ($0.805\text{ s}$ vs. $2.652\text{ s}$ at $C=1$). Across the full 6-configuration grid, `C=0.01, class_weight="balanced"` attains the highest overall $\text{ROC-AUC} = 0.76862$, while `class_weight=None` leads in AP and F1-macro—`class_weight="balanced"` drops F1-macro to $0.60247–0.61237$ due to excessive false positives ($\text{precision\_kick} \approx 0.26–0.27$).
3. Using the primal squared-hinge solver (`dual="auto"`), all 6 configurations converged cleanly with zero warnings.

---

### 4.4.3. Random Forest (`E5-random_forest`, 8 configurations)

Source: `reports/results/E5-random_forest.csv` · Figure: `reports/figures/E5-random_forest.png`.

| `max_depth` | `min_samples_leaf` | `class_weight` | F1-Macro (CV mean ± std) | Accuracy | Precision (Kick) | Recall (Kick) | F1 (Kick) | ROC-AUC (CV mean ± std) | Avg Precision | Mean Fold Fit (s) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `None` | 1 | `None` | 0.64890 ± 0.00569 | 0.90035 | 0.87959 | 0.21989 | 0.35177 | 0.76034 ± 0.01186 | 0.46509 | 10.662 |
| `None` | 1 | `balanced_subsample` | 0.64475 ± 0.00507 | 0.90008 | 0.89450 | 0.21264 | 0.34358 | 0.76488 ± 0.01098 | 0.46950 | 11.314 |
| `None` | 5 | `None` | 0.61421 ± 0.00572 | 0.89611 | 0.93004 | 0.16794 | 0.28443 | 0.77117 ± 0.01129 | 0.47368 | 4.329 |
| **`None`** | **5** | **`balanced_subsample`** | **0.66826 ± 0.00828** | **0.84793** | **0.39708** | **0.45523** | **0.42413** | **0.77254 ± 0.01146** | **0.46721** | **4.567** |
| 20 | 1 | `None` | 0.57721 ± 0.01165 | 0.89107 | 0.95524 | 0.12004 | 0.21295 | 0.76652 ± 0.01288 | 0.47096 | 3.131 |
| 20 | 1 | `balanced_subsample` | 0.66209 ± 0.00617 | 0.84241 | 0.38231 | 0.45481 | 0.41526 | 0.76827 ± 0.00977 | 0.45630 | 4.193 |
| 20 | 5 | `None` | 0.53456 ± 0.01212 | 0.88530 | 0.96165 | 0.07019 | 0.13052 | 0.76680 ± 0.01220 | 0.46694 | 2.442 |
| 20 | 5 | `balanced_subsample` | 0.63598 ± 0.00807 | 0.79221 | 0.30907 | 0.55702 | 0.39751 | 0.76913 ± 0.01093 | 0.45168 | 3.369 |

**Interpretation (Random Forest):**
1. Unlike the linear models, Random Forest exhibits a strong positive interaction between leaf regularization (`min_samples_leaf=5`) and per-tree class reweighting (`class_weight="balanced_subsample"`). The winning configuration—**`max_depth=None, min_samples_leaf=5, class_weight="balanced_subsample"`** (hash `b26c778b55e0`)—achieves **F1-macro $= 0.66826 \pm 0.00828$** and **ROC-AUC $= 0.77254 \pm 0.01146$**, outperforming both the unregularized RF baseline ($0.64890$, $+0.01936$ gain, $>2$ fold std) and both tuned linear models ($0.6560$).
2. Why does `class_weight="balanced_subsample"` succeed here when `class_weight="balanced"` failed for LR/LinearSVC? With unweighted trees (`class_weight=None`), increasing `min_samples_leaf` to 5 or capping `max_depth=20` dilutes minority-class purity in each leaf, collapsing kick recall to $0.168$ (and $0.070$ when combined with `max_depth=20`), even though ROC-AUC improves ($0.77117$). Adding `balanced_subsample` recalibrates leaf vote probabilities so moderated trees recover $45.5\%$ kick recall while keeping precision at $39.7\%$, boosting F1-kick from $0.352$ to $0.424$.
3. Conversely, pairing `balanced_subsample` with unregularized single-sample leaves (`max_depth=None, min_samples_leaf=1`) leaves each terminal node pure regardless of sample weight, so F1-macro does not improve ($0.64475$ vs. $0.64890$).
4. Setting `min_samples_leaf=5` also cuts mean fold fit time by more than half ($4.567\text{ s}$ vs. $10.662\text{ s}$ on 20-thread CPU) by pruning deep noisy leaf splits.

---

### 4.4.4. Summary of E5 Selected Configurations and One-Time E6 Holdout Results

Each winning configuration from E5 was refitted on all 58,386 training rows and evaluated **once** on the fixed 14,597-row holdout test set (`1,795` kicks, `12,802` non-kicks) via `modules.evaluation.final_eval` at the default decision threshold (`0.5` for probabilities, `0.0` for SVM margin).

| Model | Selected E5 Hyperparameters | CV F1-Macro (± fold std) | Test F1-Macro [95% Bootstrap CI] | Test Accuracy | Test Prec. (Kick) | Test Rec. (Kick) | Test F1 (Kick) | Test ROC-AUC [95% Bootstrap CI] | Test Avg Prec. | Test Fit Time (s) | Confusion `[TN, FP / FN, TP]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Random Forest** | `max_depth=None, min_samples_leaf=5, class_weight=balanced_subsample` | 0.66826 ± 0.00828 | **0.67064** [0.66036, 0.68131] | 0.84374 | 0.39054 | **0.48301** | **0.43188** | **0.77661** [0.76430, 0.78948] | **0.47960** | 6.349 | `11,449, 1,353 / 928, 867` |
| **LinearSVC** | `C=0.1, class_weight=None` | 0.65597 ± 0.00689 | 0.66154 [0.64885, 0.67542] | **0.89758** | **0.74510** | 0.25404 | 0.37889 | 0.76511 [0.75191, 0.77918] | 0.45375 | 1.505 | `12,646, 156 / 1,339, 456` |
| **Logistic Regression** | `C=10, class_weight=None` | 0.65602 ± 0.00514 | 0.65586 [0.64317, 0.66952] | 0.89669 | 0.74281 | 0.24457 | 0.36798 | 0.76417 [0.75080, 0.77772] | 0.45015 | 2.702 | `12,650, 152 / 1,356, 439` |

*(Reference for Section 5 alignment: TabNet E6 from PR #24 scored Test F1-Macro `0.65854`, Test ROC-AUC `0.73657`, Test Accuracy `0.89710`, Fit Time `138.353 s` on the exact same `test_idx`.)*

---

### 4.4.5. Model Interpretability (TH3.2)

Figures: `reports/figures/E6_rf_importance.png` and `reports/figures/E6_logreg_coef.png` (both extracted from the E6 pipelines fitted strictly on `X_train, y_train`).

- **Random Forest Gini Importance (`E6_rf_importance.png`):** `WheelType_Missing` is overwhelmingly the single most important split feature (**$0.1179$**—more than $3\times$ the second-ranked feature), directly confirming our Section 2.4 EDA finding that missing wheel specification carries a $\sim 70\%$ kick rate and validating the decision to use `constant_missing` imputation. Next come the wholesale valuation and vehicle condition features (`MMRAcquisitionAuctionCleanPrice` $0.0374$, `MMRCurrentAuctionCleanPrice` $0.0373$, `VehBCost` $0.0372$, `VehOdo` $0.0352$, `PurchDate` $0.0330$, `VehicleAge` $0.0323$), followed by `WheelType_Covers` ($0.0295$), `VehYear` ($0.0264$), and `WarrantyCost` ($0.0246$).
- **Logistic Regression Largest Coefficients (`E6_logreg_coef.png`):** Under `C=10`, the largest positive and negative log-odds weights are dominated by specific high-cardinality `Model`, `SubModel`, `Trim`, and `VNZIP1` one-hot indicators (e.g., `Model_MONTANA 3.4L V6 SFI` $-4.023$, `VNZIP1_85018` $-3.251$, `Model_SANTA FE 4WD V6` $+2.770$), together with **`WheelType_Missing` ($+2.349$)** as a major positive risk indicator. Because weaker regularization (`C=10`) permits large weights on sparse categories with as few as 10 training instances (`min_frequency=10`), these magnitudes explain both why `C=10` nudges borderline kicks past $0.5$ and why `C=0.1` maintained slightly stronger ROC-AUC generalization.
