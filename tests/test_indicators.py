import numpy as np
from core.indicators import compute_all


class TestIndicators:

    def test_returns_dataframe(self, df_up):
        r = compute_all(df_up)
        assert len(r) > 0

    def test_all_columns(self, df_up):
        r = compute_all(df_up)
        for col in ["ema8","ema21","ema50","ema200","rsi","macd","macd_sig",
                    "macd_hist","bb_mid","bb_up","bb_lo","bb_width","bb_pct",
                    "atr","adx","plus_di","minus_di","stoch_k","stoch_d",
                    "body","upper_wick","lower_wick","bull","hh","ll","hl","lh",
                    "swing_hi","swing_lo","vol_ratio"]:
            assert col in r.columns, f"Missing: {col}"

    def test_rsi_bounds(self, df_up):
        r = compute_all(df_up)
        rsi = r["rsi"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_stoch_bounds(self, df_up):
        r = compute_all(df_up)
        k = r["stoch_k"].dropna()
        assert (k >= 0).all() and (k <= 100).all()

    def test_atr_positive(self, df_up):
        r = compute_all(df_up)
        assert (r["atr"].dropna() > 0).all()

    def test_bb_ordering(self, df_up):
        r = compute_all(df_up)
        assert (r["bb_up"] >= r["bb_mid"]).all()
        assert (r["bb_mid"] >= r["bb_lo"]).all()

    def test_uptrend_ema_stack(self, df_up):
        r = compute_all(df_up)
        last = r.iloc[-1]
        assert last["ema8"] > last["ema21"]

    def test_downtrend_ema_stack(self, df_down):
        r = compute_all(df_down)
        last = r.iloc[-1]
        assert last["ema8"] < last["ema21"]

    def test_no_nan_after_warmup(self, df_up):
        import pandas as pd
        r = compute_all(df_up)
        tail = r.iloc[60:]
        # Allow vol_ratio NaN only (zero volume edge case)
        cols = [c for c in r.columns if c != "vol_ratio"]
        assert tail[cols].isnull().sum().sum() == 0

    def test_bull_flag(self, raw_df):
        r = compute_all(raw_df)
        assert set(r["bull"].unique()).issubset({0, 1})
