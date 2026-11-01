import numpy as np
import pandas as pd
from modules.eda import (
    COLUMN_INFO,
    categorical_summary,
    co_missing_patterns,
    data_dictionary,
    disguised_missing,
    kick_rate_by_category,
    label_distribution,
    missing_table,
    mmr_correlation_matrix,
    numeric_summary,
    temporal_and_derived_summary,
    wheel_type_redundancy,
)


def make_dummy_data():
    X = pd.DataFrame({
        "PurchDate": [1231113600, 1231113600 + 86400 * 100],  # 2009-01-05
        "VehYear": [2005.0, 2006.0],
        "VehicleAge": [4, 3],
        "Make": ["FORD", "CHEVROLET"],
        "Model": ["TAURUS", "MALIBU"],
        "Trim": ["SE", "LS"],
        "SubModel": ["SEDAN", "SEDAN"],
        "WheelTypeID": ["1", "2"],
        "WheelType": ["Alloy", "Covers"],
        "MMRAcquisitionAuctionAveragePrice": [5000.0, 6000.0],
        "MMRAcquisitionAuctionCleanPrice": [6000.0, 7000.0],
        "VehBCost": [4000.0, 5000.0],
        "WarrantyCost": [1000.0, 1200.0],
    })
    y = pd.Series([0, 1])
    return X, y


def test_eda_summaries():
    X, y = make_dummy_data()
    dict_df = data_dictionary(X)
    assert len(dict_df) == len(X.columns)
    assert "leak_suspect" in dict_df.columns

    num_df = numeric_summary(X)
    assert "mean" in num_df.columns
    assert "n_outliers" in num_df.columns

    cat_df = categorical_summary(X)
    assert "n_unique" in cat_df.columns

    wt_df = wheel_type_redundancy(X)
    assert not wt_df.empty

    kick_df = kick_rate_by_category(X, y, "WheelType")
    assert "kick_pct" in kick_df.columns

    temp_res = temporal_and_derived_summary(X, y)
    assert temp_res["n_duplicates"] == 0
    assert temp_res["age_match_pct"] == 100.0
