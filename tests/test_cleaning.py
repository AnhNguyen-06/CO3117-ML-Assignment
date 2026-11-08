import numpy as np
import pandas as pd
from modules.cleaning import clean, MMR_PRICE_COLS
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

def test_clean_zero_price_as_missing_false():
    data = {
        "MMRAcquisitionAuctionAveragePrice": [0.0, 1.0, 5000.0],
    }

    df = pd.DataFrame(data)
    df_clean = clean(df, zero_price_as_missing=False)
    assert (df_clean["MMRAcquisitionAuctionAveragePrice"] == df["MMRAcquisitionAuctionAveragePrice"]).all()

def test_clean_mmr_price_cols_handles_le_one():
    data = {col: [0.0, 1.0, 5000.0, np.nan] for col in MMR_PRICE_COLS}
    df = pd.DataFrame(data)
    df_clean = clean(df, zero_price_as_missing=True)
    for col in MMR_PRICE_COLS:
        initial_le_one = (df[col] <= 1.0).sum()
        new_nans = df_clean[col].isna().sum() - df[col].isna().sum()
        assert new_nans == initial_le_one


def test_run_e1b_benchmark():
    from modules.missing import run_e1b_benchmark
    data = {
        "VehYear": [2005.0] * 30,
        "VehicleAge": [4.0] * 30,
        "VehOdo": [float(i * 1000) for i in range(30)],
        "VehBCost": [float(i * 500) for i in range(30)],
        "WarrantyCost": [float(i * 100) for i in range(30)],
    }
    df = pd.DataFrame(data)
    res = run_e1b_benchmark(df, n_sample=30, seeds=(42,), drop_rates=(0.2,), imputers=("mean",))
    assert not res.empty
    assert "nrmse_avg_mean" in res.columns
    assert "drop_rate" in res.columns
    assert res.iloc[0]["drop_rate"] == "20%"

