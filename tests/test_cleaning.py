import numpy as np
import pandas as pd
from modules.cleaning import clean
from modules.missing import make_numeric_imputer, make_categorical_imputer


def test_clean_preserves_row_count_and_handles_zeros():
    data = {
        "WheelTypeID": [1, 2, 1],
        "WheelType": ["Alloy", "Covers", "Alloy"],
        "MMRAcquisitionAuctionAveragePrice": [0.0, 5000.0, 0.0],
        "MMRCurrentAuctionAveragePrice": [4000.0, 0.0, 6000.0],
        "PRIMEUNIT": [np.nan, "YES", np.nan],
        "AUCGUART": [np.nan, "GREEN", np.nan],
        "VNZIP1": [75061, 75062, 75061],
    }
    df = pd.DataFrame(data)

    df_clean = clean(df, zero_price_as_missing=True, drop_sparse=False)

    assert len(df_clean) == len(df)
    assert "WheelTypeID" not in df_clean.columns
    assert df_clean["MMRAcquisitionAuctionAveragePrice"].isna().sum() == 2
    assert df_clean["MMRCurrentAuctionAveragePrice"].isna().sum() == 1


def test_clean_drop_sparse():
    data = {
        "PRIMEUNIT": [np.nan, "YES"],
        "AUCGUART": [np.nan, "GREEN"],
        "Price": [1000, 2000],
    }
    df = pd.DataFrame(data)
    df_clean = clean(df, drop_sparse=True)
    assert "PRIMEUNIT" not in df_clean.columns
    assert "AUCGUART" not in df_clean.columns


def test_imputers():
    imp_num = make_numeric_imputer("median", add_indicator=True)
    imp_cat = make_categorical_imputer("constant_missing")
    assert imp_num.strategy == "median"
    assert imp_cat.fill_value == "Missing"