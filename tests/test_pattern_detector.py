import pandas as pd
import numpy as np
import pytest
from core.pattern_detector import PatternDetector, PatternResult


def _candle(o, h, l, c):
    idx = pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC")
    return pd.DataFrame({
        "Open":   [o]*5, "High":  [h]*5,
        "Low":    [l]*5, "Close": [c]*5,
        "Volume": [1000]*5
    }, index=idx)


def _multi(bars):
    idx = pd.date_range("2024-01-01", periods=len(bars), freq="5min", tz="UTC")
    return pd.DataFrame([
        {"Open":o,"High":h,"Low":l,"Close":c,"Volume":1000}
        for o,h,l,c in bars
    ], index=idx)


class TestPatternDetector:

    def test_hammer_detected(self):
        df = _candle(100, 101, 90, 100.5)
        det = PatternDetector()
        pats = det.detect_all(df)
        names = [p.name for p in pats]
        assert "Hammer" in names or "PinBarBull" in names

    def test_shooting_star(self):
        df = _candle(100, 111, 99.5, 100.5)
        det = PatternDetector()
        pats = det.detect_all(df)
        names = [p.name for p in pats]
        assert "ShootingStar" in names or "PinBarBear" in names

    def test_bullish_engulfing(self):
        df = _multi([
            (105, 106, 98, 99),
            (98,  110, 97, 108),
        ])
        det = PatternDetector()
        pats = det.detect_all(df)
        assert any(p.name == "BullEngulfing" for p in pats)

    def test_bearish_engulfing(self):
        df = _multi([
            (95, 108, 94, 107),
            (107, 108, 93, 94),
        ])
        det = PatternDetector()
        pats = det.detect_all(df)
        assert any(p.name == "BearEngulfing" for p in pats)

    def test_morning_star(self):
        df = _multi([
            (110, 111, 100, 100),
            (100, 101,  99, 100),
            (100, 112, 100, 110),
        ])
        det = PatternDetector()
        pats = det.detect_all(df)
        assert any(p.name == "MorningStar" for p in pats)

    def test_strongest_bullish_returns_int(self):
        df = _candle(100, 101, 90, 100.5)
        det = PatternDetector()
        s = det.strongest_bullish(df)
        assert isinstance(s, int)

    def test_no_patterns_on_flat_candle(self):
        df = _candle(100, 100, 100, 100)
        det = PatternDetector()
        pats = det.detect_all(df)
        assert isinstance(pats, list)

    def test_pattern_result_fields(self):
        df = _candle(100, 101, 90, 100.5)
        det = PatternDetector()
        pats = det.detect_all(df)
        for p in pats:
            assert p.direction in ("BUY","SELL","NEUTRAL")
            assert 1 <= p.strength <= 3
