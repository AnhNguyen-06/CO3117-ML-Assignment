# Section 2 Draft: Dataset and Exploratory Data Analysis (EDA)

> **Author:** Cao Đức Thành (`TH2.2`)  
> **Target Section:** Section 2 of Course Report  
> **Dataset:** "Don't Get Kicked" (Kick), OpenML ID 41162  
> **Partitioning Context:** Analysis performed strictly on the training partition ($N_{\text{train}} = 58,386$ instances, stratified holdout $80\%$, seed 2026) to prevent test data leakage.

---

## 2. Dataset Overview and Exploratory Data Analysis

### 2.1. Problem Formulation and Data Dictionary
The objective of the Carvana "Don't Get Kicked" challenge is to predict whether a pre-owned vehicle purchased at an auto auction possesses hidden mechanical, structural, or documentation defects that render it an unviable transaction (referred to as a "kick"). This is formalized as a supervised binary classification task:
$$y \in \{0, 1\}$$
where $y = 1$ indicates that the vehicle is a "kick" (`IsBadBuy = 1`), and $y = 0$ denotes an acceptable purchase.

The dataset comprises 33 initial attributes covering vehicle specifications (make, model, trim, submodel, body style, transmission, drive wheel type, size), transaction history (auction house, purchase date, acquisition location, purchaser ID), odometer readings, warranty costs, acquisition costs, and eight distinct benchmark market valuation metrics provided by Manheim Market Report (MMR).

```
+----------------------------------------------------------------------------------------------------+
| Feature Group        | Examples                                             | Data Types           |
+----------------------------------------------------------------------------------------------------+
| Target               | IsBadBuy (0: Good, 1: Kick)                         | Integer / Binary     |
| Specifications       | Make, Model, SubModel, Trim, Body, WheelType        | Categorical (Nominal)|
| Vehicle Dimensions   | VehYear, VehicleAge, VehOdo                          | Numerical (Discrete) |
| Transaction Info     | Auction, PurchDate, VNST, VNZIP1, BYRNO              | Temporal / Spatial   |
| Financial / Cost     | VehBCost, WarrantyCost                               | Numerical (Cont.)    |
| Benchmark Prices     | MMRAcquisition*, MMRCurrent* (8 metrics)             | Numerical (Cont.)    |
+----------------------------------------------------------------------------------------------------+
```

### 2.2. Class Imbalance and Metric Selection Rationale
In the training split, 7,181 out of 58,386 vehicles are labeled as kicks (51,205 normal), yielding an overall positive class prevalence of **$12.30\%$** (a class imbalance ratio of approximately $1:7.13$). 

Because of this severe skew, standard classification Accuracy is fundamentally uninformative (a naive majority-class dummy predictor achieves $87.70\%$ accuracy while failing to identify any problematic vehicle). Consequently, model evaluation and cross-validation selection throughout this study prioritize:
1. **F1-Macro:** The unweighted harmonic mean of F1 scores across both classes, ensuring equal penalization for minority-class errors.
2. **F1-Minority (F1-Kick), Precision-Kick, and Recall-Kick:** Crucial for operational viability, reflecting the financial cost of false negatives (buying a lemon) versus false positives (passing on a profitable car).
3. **ROC-AUC and Average Precision (PR-AUC):** Threshold-independent discriminative measures evaluated on continuous confidence scores / decision margins.

### 2.3. Missing Data Patterns and Disguised Missingness
Systematic missing-value analysis revealed two distinct forms of unobserved data:

1. **Explicit Missingness:**
   - Sparse transaction columns: `PRIMEUNIT` and `AUCGUART` exhibit $> 95.3\%$ missing values (55,647 rows, $95.31\%$), representing specialized auction guarantee programs that are rarely populated.
   - Categorical vehicle descriptors: `WheelType` contains 2,540 explicit `NaN` entries ($4.35\%$) and `Trim` contains 1,890 explicit `NaN` entries ($3.24\%$).
   - Auxiliary columns: `Size` ($0.01\%$), `SubModel` ($0.01\%$), `Color` ($0.01\%$), and `Transmission` ($0.01\%$) contain minor missing proportions ($< 0.1\%$).

2. **Disguised Missingness in Benchmark Valuations:**
   - In standard inspection, the eight MMR price features appear to have negligible missingness ($< 0.44\%$).
   - However, value distribution analysis on the training split (`n = 58,386`) identified that exactly **696 rows** across all four `MMRAcquisition*` columns and **422 rows** across all four `MMRCurrent*` columns contain sentinel values $\le 1.0$ (predominantly $0.0$ and $1.0$).
   - In the context of wholesale automobile trading, a transaction price $\le \$1.00$ is economically impossible; these values represent recorded placeholders for unpriced lots.
   - **Pipeline Implication:** The data cleaning stage explicitly maps all $\text{MMR} \le 1.0$ to standard `NaN` before downstream feature transformation to prevent distortion of linear scale metrics and covariance structures.

```
+------------------------------------------------------+-----------------------------------------------+
| Raw Status (Before Cleaning, Train n=58,386)        | Cleaned Status (After zero_price_as_missing)  |
+------------------------------------------------------+-----------------------------------------------+
| MMRAcquisitionAuctionAveragePrice: 16 NaNs, 696 <= 1 | MMRAcquisitionAuctionAveragePrice: 712 NaNs   |
| MMRCurrentAuctionAveragePrice:    257 NaNs, 422 <= 1 | MMRCurrentAuctionAveragePrice:    679 NaNs    |
+------------------------------------------------------+-----------------------------------------------+
```

### 2.4. Informative Missingness: WheelType as a Strong Risk Predictor
An investigation into missing-at-random (MAR) vs. missing-not-at-random (MNAR) dynamics uncovered a striking predictive signal:
- Vehicles with recorded `WheelType = Alloy` exhibit an auction kick rate of **$11.07\%$**.
- Vehicles with recorded `WheelType = Covers` exhibit an auction kick rate of **$8.08\%$**.
- In stark contrast, vehicles with **missing `WheelType` (`NaN`)** suffer a catastrophic kick rate of **$70.04\%$** ($1,779$ kicks out of $2,540$ missing entries).

This establishes that the absence of wheel specification strongly correlates with salvage condition, missing documentation, or neglected maintenance.
- **Pipeline Implication:** Imputing missing categorical entries via mode replacement (`most_frequent`) would completely erase this critical signal. Instead, missing categorical values must be imputed with a dedicated `'Missing'` indicator token (`constant_missing`) to preserve the risk pattern for downstream estimators.

### 2.5. Multicollinearity among Market Valuation Attributes
Pearson correlation analysis across the eight MMR price features demonstrated extreme collinearity, with pairwise coefficients consistently exceeding $r \in [0.863, 0.990]$:
- Acquisition Auction Average vs. Acquisition Auction Clean: $r = 0.990$
- Acquisition Retail Average vs. Acquisition Retail Clean: $r = 0.990$
- Current Auction Average vs. Current Auction Clean: $r = 0.990$
- Current Retail Average vs. Current Retail Clean: $r = 0.989$
- Current Market Prices vs. Acquisition Prices: $r \approx 0.86 - 0.96$

Such severe linear redundancy destabilizes unregularized linear models and inflates coefficient variance.
- **Pipeline Implication:** Motivated the inclusion of **Dimensionality Reduction via PCA (E4)** to capture $90\%–95\%$ variance in orthogonal components, and guided **Feature Engineering (E8)** to condense absolute price levels into normalized relative spreads (e.g., Acquisition-to-Cost ratios and Market Spread differentials).

### 2.6. Categorical Cardinality and Redundancy
Categorical attribute profiling highlighted high-cardinality nominal variables:
- `Model`: 1,014 unique categories ($53.25\%$ appearing with fewer than 10 occurrences).
- `SubModel`: 838 unique categories ($56.92\%$ rare).
- `Trim`: 132 unique categories ($34.09\%$ rare).
- `VNZIP1` (Postal prefix): 152 unique categories.
- `BYRNO` (Buyer ID): 73 unique categories.

Direct unconstrained One-Hot Encoding would expand the feature space into over 2,200 sparse dimensions, inducing severe sparsity and computational overhead.
- Furthermore, structural redundancy was verified between `WheelTypeID` and `WheelType`: the two attributes exhibit an exact 1-to-1 isomorphism (ID 1 = Alloy, ID 2 = Covers, ID 3 = Special).
- **Pipeline Implication:** `WheelTypeID` is permanently dropped during initial cleaning. High-cardinality nominals are handled through infrequent-level binning (`min_frequency = 10`), Ordinal Encoding, or Cross-Validated Target Encoding (`E2`).

### 2.7. Temporal Trends and Feature Consistency
- **PurchDate:** Dates span from January 5, 2009 to December 30, 2010. Quarterly kick rates fluctuate moderately between $9.45\%$ (2009-Q2) and $14.61\%$ (2010-Q1). Raw timestamps are excluded to prevent temporal overfitting, but relative age at purchase is preserved.
- **Derived Feature Verification:** `VehicleAge` was validated against $\text{PurchYear} - \text{VehYear}$. An exact match is observed in $99.99\%$ of rows, confirming data integrity with zero computational drift.
