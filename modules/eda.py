import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MISSING_TOKENS = {"?", "unknown", "null", "none", "na", "n/a", ""}

COLUMN_INFO = {
    "PurchDate": ("date", "Date the vehicle was purchased at auction (stored as Unix seconds)"),
    "Auction": ("categorical", "Auction provider at which the vehicle was purchased"),
    "VehYear": ("numeric", "Manufacturer's year of the vehicle"),
    "VehicleAge": ("numeric", "Years elapsed since the manufacturer's year"),
    "Make": ("categorical", "Vehicle manufacturer"),
    "Model": ("categorical", "Vehicle model"),
    "Trim": ("categorical", "Vehicle trim level"),
    "SubModel": ("categorical", "Vehicle submodel"),
    "Color": ("categorical", "Vehicle color"),
    "Transmission": ("categorical", "Transmission type (automatic, manual)"),
    "WheelTypeID": ("categorical", "Type id of the vehicle wheel, a code for WheelType"),
    "WheelType": ("categorical", "Wheel type description (Alloy, Covers, Special)"),
    "VehOdo": ("numeric", "Odometer reading"),
    "Nationality": ("categorical", "Manufacturer's country"),
    "Size": ("categorical", "Size category of the vehicle (compact, SUV, ...)"),
    "TopThreeAmericanName": ("categorical", "Whether the manufacturer is one of the top three American makers"),
    "MMRAcquisitionAuctionAveragePrice": ("numeric", "Auction price, average condition, at time of purchase"),
    "MMRAcquisitionAuctionCleanPrice": ("numeric", "Auction price, above-average condition, at time of purchase"),
    "MMRAcquisitionRetailAveragePrice": ("numeric", "Retail price, average condition, at time of purchase"),
    "MMRAcquisitonRetailCleanPrice": ("numeric", "Retail price, above-average condition, at time of purchase"),
    "MMRCurrentAuctionAveragePrice": ("numeric", "Auction price, average condition, as of current day"),
    "MMRCurrentAuctionCleanPrice": ("numeric", "Auction price, above-average condition, as of current day"),
    "MMRCurrentRetailAveragePrice": ("numeric", "Retail price, average condition, as of current day"),
    "MMRCurrentRetailCleanPrice": ("numeric", "Retail price, above-average condition, as of current day"),
    "PRIMEUNIT": ("categorical", "Whether the vehicle would have a higher demand than a standard purchase"),
    "AUCGUART": ("ordinal", "Guarantee level given by the auction (green = guaranteed, red = sold as is)"),
    "BYRNO": ("id", "Unique number of the buyer that purchased the vehicle"),
    "VNZIP1": ("categorical", "Zip code where the car was purchased"),
    "VNST": ("categorical", "State where the car was purchased"),
    "VehBCost": ("numeric", "Acquisition cost paid for the vehicle at time of purchase"),
    "IsOnlineSale": ("categorical", "Whether the vehicle was originally purchased online"),
    "MMRAcquisitonRetailCleanPrice": ("numeric", "Retail price, above-average condition, at time of purchase"),
    "MMRCurrentAuctionAveragePrice": ("numeric", "Auction price, average condition, as of current day"),
    "MMRCurrentAuctionCleanPrice": ("numeric", "Auction price, above-average condition, as of current day"),
    "MMRCurrentRetailAveragePrice": ("numeric", "Retail price, average condition, as of current day"),
    "MMRCurrentRetailCleanPrice": ("numeric", "Retail price, above-average condition, as of current day"),
    "PRIMEUNIT": ("categorical", "Whether the vehicle would have a higher demand than a standard purchase"),
    "AUCGUART": ("ordinal", "Guarantee level given by the auction (green = guaranteed, red = sold as is)"),
    "BYRNO": ("id", "Unique number of the buyer that purchased the vehicle"),
    "VNZIP1": ("categorical", "Zip code where the car was purchased"),
    "VNST": ("categorical", "State where the car was purchased"),
    "VehBCost": ("numeric", "Acquisition cost paid for the vehicle at time of purchase"),
    "IsOnlineSale": ("categorical", "Whether the vehicle was originally purchased online"),
    "WarrantyCost": ("numeric", "Warranty price (36 months, 36K miles)"),
}

LEAK_SUSPECTS = {col for col in COLUMN_INFO if col.startswith("MMRCurrent")}

def data_dictionary(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": X.columns,
        "meaning": [COLUMN_INFO.get(col, ("", ""))[1] for col in X.columns],
        "kind": [COLUMN_INFO.get(col, ("", ""))[0] for col in X.columns],
        "dtype": X.dtypes.astype(str).values,
        "n_unique": X.nunique().values,
        "missing_pct": (X.isna().mean() * 100).round(2).values,
        "example": [s.dropna().iloc[0] if s.notna().any() else np.nan for _, s in X.items()],
        "leak_suspect": [col in LEAK_SUSPECTS for col in X.columns],
    })


def missing_table(X: pd.DataFrame) -> pd.DataFrame:
    counts = X.isna().sum()
    counts = counts[counts > 0].sort_values(ascending=False)
    return pd.DataFrame({"n_missing": counts, "missing_pct": (counts / len(X) * 100).round(2)})


def co_missing_patterns(X: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    na = X.loc[:, X.isna().any()].isna()
    na = na[na.any(axis=1)]
    patterns = na.apply(lambda row: ", ".join(row.index[row]), axis=1)
    counts = patterns.value_counts().head(top)
    return counts.rename_axis("missing_columns").reset_index(name="n_rows")


def disguised_missing(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        s = X[col].dropna()
        if col.startswith("MMR"):
            rows.append((col, "price = 0", int((s == 0).sum())))
        elif s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype):
            tokens = s.astype(str).str.strip().str.lower()
            for token, n in tokens[tokens.isin(MISSING_TOKENS)].value_counts().items():
                rows.append((col, f"token '{token}'", int(n)))
    out = pd.DataFrame(rows, columns=["column", "kind", "n_rows"])
    return out[out["n_rows"] > 0].reset_index(drop=True)


def plot_missing_heatmap(X: pd.DataFrame, n: int = 3000, seed: int = 2026):
    cols = X.columns[X.isna().any()]
    sample = X[cols].sample(n=min(n, len(X)), random_state=seed)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(sample.isna().to_numpy(), aspect="auto", cmap="gray_r", interpolation="nearest")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(f"{len(sample)} random rows")
    ax.set_title("Missing values (black = NaN)")
    fig.tight_layout()
    return fig

def label_distribution(y: pd.Series) -> pd.DataFrame:
    """Row count and share of each class."""
    counts = y.value_counts().sort_index()
    return pd.DataFrame({"n_rows": counts, "pct": (counts / len(y) * 100).round(2)})


def kick_rate_by_missing(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """For each column with NaN: % kick among rows where it is missing, and among rows where it is present."""
    rows = []
    for col in X.columns[X.isna().any()]:
        missing = X[col].isna()
        rows.append((col, int(missing.sum()), y[missing].mean() * 100, y[~missing].mean() * 100))
    out = pd.DataFrame(rows, columns=["column", "n_missing", "kick_pct_missing", "kick_pct_present"]).round(2)
    return out.sort_values("n_missing", ascending=False).reset_index(drop=True)


def plot_kick_rate_by_missing(table: pd.DataFrame, overall_pct: float, min_missing: int = 30):
    """Bars from kick_rate_by_missing; columns wiaN are left out as too noisy."""
    t = table[table["n_missing"] >= min_missing]
    x, w = np.arange(len(t)), 0.4
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, t["kick_pct_missing"], w, label="column missing")
    ax.bar(x + w / 2, t["kick_pct_present"], w, label="column present")
    ax.axhline(overall_pct, color="gray", linestyle="--", linewidth=1, label=f"all train rows ({overall_pct:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(t["column"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("% kick (train)")
    ax.set_title("Kick rate when a column is missing vs present")
    ax.legend()
    fig.tight_layout()
    return fig