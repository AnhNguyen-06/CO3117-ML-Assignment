import numpy as np
import pandas as pd

MMR_PRICE_COLS = [
    "MMRAcquisitionAuctionAveragePrice",
    "MMRAcquisitionAuctionCleanPrice",
    "MMRAcquisitionRetailAveragePrice",
    "MMRAcquisitonRetailCleanPrice",  # Original typo preserved
    "MMRCurrentAuctionAveragePrice",
    "MMRCurrentAuctionCleanPrice",
    "MMRCurrentRetailAveragePrice",
    "MMRCurrentRetailCleanPrice",
]

SPARSE_COLS = ["PRIMEUNIT", "AUCGUART"]
CATEGORY_COLS = ["VNZIP1", "BYRNO", "IsOnlineSale"]

def clean(X: pd.DataFrame, zero_price_as_missing: bool = True, drop_sparse: bool = False) -> pd.DataFrame:
    df = X.copy()

    if "WheelTypeID" in df.columns:
        df = df.drop(columns=["WheelTypeID"])
    
    if zero_price_as_missing:
        for col in MMR_PRICE_COLS:
            if col in df.columns:
<<<<<<< HEAD
                df[col] = df[col].replace(0.0, np.nan)
=======
                df[col] = df[col].mask(df[col] <= 1.0)
>>>>>>> origin/main
    
    if drop_sparse:
        cols_to_drop = [c for c in SPARSE_COLS if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

    for col in CATEGORY_COLS:
        if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("category")

    return df