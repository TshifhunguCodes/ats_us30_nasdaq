import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock
from core.signal_engine import SignalEngine, Signal


def _make_df(n=300, trend="up", base=35000.0):
    np.random.seed(99)
    if trend == "up":
        prices = base + np.cumsum(np.abs(np.random.randn(n)) * 40)
    else:
        prices = base - np.cumsum(np.abs(np.random.randn(n)) * 40)
    prices = np.maximum(prices, 1.0)
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({
        "Open":   prices - 5,
        "High":   prices + np.abs(np.random.randn(n)) * 20,
        "Low":    prices - np.abs(np.random.randn(n)) * 20,
        "Close":  prices,
        "Volume": np.random.randint(1000, 5000, n).astype(float),
    }, index=idx)


def mock_conn(trend="up"):
    c = MagicMock()
    c.get_ohlcv.return_value = _make_df(300, trend)
    return c


class TestSignalEngine:

    def test_evaluate_scalp_returns_signal(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_scalp("US30")
        assert isinstance(sig, Signal)

    def test_direction_valid(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_scalp("US30")
        assert sig.direction in ("BUY", "SELL", "NONE")

    def test_mode_is_scalp(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_scalp("US30")
        assert sig.mode == "SCALP"

    def test_swing_mode(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_swing("US30")
        assert sig.mode == "SWING"

    def test_score_in_range(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_scalp("US30")
        assert 0 <= sig.score <= 10

    def test_none_on_no_data(self):
        c = MagicMock()
        c.get_ohlcv.return_value = None
        eng = SignalEngine(c)
        sig = eng.evaluate_scalp("US30")
        assert sig.direction == "NONE"

    def test_uptrend_no_sell_scalp(self):
        eng = SignalEngine(mock_conn("up"))
        sig = eng.evaluate_scalp("US30")
        assert sig.direction != "SELL"

    def test_downtrend_no_buy_scalp(self):
        eng = SignalEngine(mock_conn("down"))
        sig = eng.evaluate_scalp("US30")
        assert sig.direction != "BUY"

    def test_signal_has_reason(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_scalp("US30")
        assert isinstance(sig.reason, str)

    def test_pattern_field(self):
        eng = SignalEngine(mock_conn())
        sig = eng.evaluate_scalp("US30")
        assert sig.pattern in ("PULLBACK","RETRACEMENT","DEEP_RETRACE",
                                "CONTINUATION","REVERSAL","NONE")
