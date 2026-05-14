import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest


def _df(n=300, trend="up", base=35000.0, seed=42):
    np.random.seed(seed)
    noise = np.random.randn(n) * 50
    if trend == "up":
        prices = base + np.cumsum(np.abs(np.random.randn(n)) * 30) + noise
    elif trend == "down":
        prices = base - np.cumsum(np.abs(np.random.randn(n)) * 30) + noise
    else:
        prices = base + noise
    prices = np.maximum(prices, 1)
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({
        "Open":   prices - np.abs(np.random.randn(n)) * 10,
        "High":   prices + np.abs(np.random.randn(n)) * 30,
        "Low":    prices - np.abs(np.random.randn(n)) * 30,
        "Close":  prices,
        "Volume": np.random.randint(1000, 5000, n).astype(float),
    }, index=idx)


@pytest.fixture
def df_up():   return _df(trend="up")
@pytest.fixture
def df_down(): return _df(trend="down")
@pytest.fixture
def df_flat(): return _df(trend="flat")
@pytest.fixture
def raw_df():  return _df()
