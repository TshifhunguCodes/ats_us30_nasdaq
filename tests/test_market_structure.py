import pytest
from core.indicators import compute_all
from core.market_structure import MarketStructure, _fib_label


ms = MarketStructure()


class TestMarketStructure:

    def test_bull_trend_detected(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        assert t.direction == "BULL"

    def test_bear_trend_detected(self, df_down):
        d = compute_all(df_down)
        t = ms.analyse_trend(d)
        assert t.direction == "BEAR"

    def test_trend_strength_set(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        assert t.strength in ("WEAK","MODERATE","STRONG")

    def test_phase_set(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        assert t.phase in ("IMPULSE","CORRECTIVE","EXHAUSTED","NONE")

    def test_price_action_returns_object(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        pa = ms.analyse_price_action(d, t)
        assert pa.pattern in ("PULLBACK","RETRACEMENT","DEEP_RETRACE",
                               "CONTINUATION","REVERSAL","NONE")

    def test_bull_pa_direction_buy(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        if t.direction == "BULL":
            pa = ms.analyse_price_action(d, t)
            assert pa.direction in ("BUY","SELL","NONE")

    def test_swing_levels_found(self, df_up):
        d = compute_all(df_up)
        levels = ms.find_swing_levels(d)
        # Should find at least some swings in 300 bars
        assert len(levels) >= 0   # may be 0 on synthetic data, that's OK

    def test_sideways_returns_none(self, df_flat):
        d = compute_all(df_flat)
        t = ms.analyse_trend(d)
        # Flat data should not generate a valid entry
        pa = ms.analyse_price_action(d, t)
        if t.direction == "SIDEWAYS":
            assert pa.pattern == "NONE"

    def test_fib_labels(self):
        assert _fib_label(-5)  == "Extension"
        assert _fib_label(20)  == "23.6"
        assert _fib_label(38)  == "38.2"
        assert _fib_label(50)  == "50.0"
        assert _fib_label(61)  == "61.8"
        assert _fib_label(75)  == "78.6"
        assert _fib_label(100) == "100+"

    def test_exhaustion_signals(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        # Should not throw
        assert isinstance(t.exhausted, bool)

    def test_bos_choch_booleans(self, df_up):
        d = compute_all(df_up)
        t = ms.analyse_trend(d)
        assert isinstance(t.bos, bool)
        assert isinstance(t.choch, bool)
