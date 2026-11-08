"""A small synthetic table shaped like Kick, shared by the runner tests."""
import numpy as np
import pandas as pd

N_ROWS = 2000


def kick_like(n=N_ROWS, seed=0):
    """Numeric prices with zeros and NaN, low- and high-cardinality categories, a WheelTypeID duplicate column."""
    rng = np.random.default_rng(seed)
    price = rng.normal(6000, 1500, n).round()
    price[rng.random(n) < 0.02] = 0
    price[rng.random(n) < 0.02] = np.nan
    wheel = rng.choice(["Alloy", "Covers", None], n, p=[0.5, 0.4, 0.1])
    X = pd.DataFrame({
        "VehOdo": rng.normal(70000, 15000, n),
        "VehicleAge": rng.integers(1, 9, n).astype("uint8"),
        "MMRAcquisitionAuctionAveragePrice": price,
        "WheelType": pd.Categorical(wheel),
        "WheelTypeID": pd.Categorical(np.where(wheel == "Alloy", "1", "2")),
        "Auction": pd.Categorical(rng.choice(["ADESA", "MANHEIM", "OTHER"], n)),
        "Model": pd.Categorical(rng.choice([f"M{i}" for i in range(120)], n)),
    })
    logit = -2 + 2.5 * (wheel == None) + (X["VehOdo"] - 70000) / 30000  # noqa: E711
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="IsBadBuy")
    return X, y
