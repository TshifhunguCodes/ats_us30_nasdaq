"""
Feature engineering pipeline — generates intelligence columns for backtesting.
Adapted from AQRS for multi-symbol support.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs())
    ).fillna(0.0)
    return tr.rolling(period).mean()


def build_m5_features(df_m5: pd.DataFrame) -> pd.DataFrame:
    """Build M5 features: indicators, momentum, volatility, volume."""
    df = df_m5.sort_values("time").reset_index(drop=True).copy()
    # Time features
    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek
    # Moving averages
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["ema8"] = df["close"].ewm(span=8, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema_slope"] = df["ema21"].diff()
    # Price action
    df["candle_range"] = df["high"] - df["low"]
    df["body"] = abs(df["close"] - df["open"])
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["is_bullish"] = (df["close"] > df["open"]).astype(int)
    df["momentum"] = df["close"].diff()
    # Volatility
    df["atr"] = compute_atr(df, 14)
    df["avg_range_20"] = df["candle_range"].rolling(20).mean()
    df["atr_expansion"] = (df["atr"] > df["atr"].rolling(20).mean() * 1.1).astype(int)
    # RSI
    df["rsi"] = compute_rsi(df["close"], 14)
    # MACD
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    # Volume
    df["vol_avg"] = df["tick_volume"].rolling(20).mean()
    df["volume_spike"] = (df["tick_volume"] > df["vol_avg"] * 1.5).astype(int)
    df["volume_ratio"] = df["tick_volume"] / df["vol_avg"].replace(0, np.nan)
    # Market structure (simple BOS)
    df["prev_high"] = df["high"].shift(1)
    df["prev_low"] = df["low"].shift(1)
    df["bos_up"] = (df["high"] > df["prev_high"]).astype(int)
    df["bos_down"] = (df["low"] < df["prev_low"]).astype(int)
    # Trend state
    df["trend"] = "NEUTRAL"
    df.loc[(df["ema8"] > df["ema21"]) & (df["close"] > df["ma50"]), "trend"] = "BULLISH"
    df.loc[(df["ema8"] < df["ema21"]) & (df["close"] < df["ma50"]), "trend"] = "BEARISH"
    # Market state (regime)
    df["direction"] = df["is_bullish"]
    df["flip"] = (df["direction"] != df["direction"].shift(1)).astype(int)
    df["flip_count_10"] = df["flip"].rolling(10).sum()
    df["market_state"] = "RANGING"
    df.loc[(df["flip_count_10"] <= 3) & (df["candle_range"] > df["avg_range_20"]), "market_state"] = "TRENDING"
    df.loc[df["flip_count_10"] >= 6, "market_state"] = "CHOPPY"
    df.loc[df["candle_range"] > df["avg_range_20"] * 2, "market_state"] = "VOLATILE"
    return df


def build_h1_context(df_h1: pd.DataFrame) -> pd.DataFrame:
    """Build H1 context features."""
    df = df_h1.sort_values("time").reset_index(drop=True).copy()
    df = build_smc_features(df, prefix="h1_")
    df["h1_ma20"] = df["close"].rolling(20).mean()
    df["h1_momentum"] = df["close"].diff()
    df["h1_trend"] = "NEUTRAL"
    df.loc[df["h1_structure_bias"] == "BULLISH", "h1_trend"] = "BULLISH"
    df.loc[df["h1_structure_bias"] == "BEARISH", "h1_trend"] = "BEARISH"
    df["h1_bias"] = "NEUTRAL"
    bullish = (df["h1_structure_bias"] == "BULLISH") & (df["close"] > df["h1_ma20"])
    bearish = (df["h1_structure_bias"] == "BEARISH") & (df["close"] < df["h1_ma20"])
    df.loc[bullish, "h1_bias"] = "BULLISH"
    df.loc[bearish, "h1_bias"] = "BEARISH"
    return df[["time", "h1_prev_high", "h1_prev_low", "h1_bos_up", "h1_bos_down",
               "h1_choch_up", "h1_choch_down", "h1_structure_bias",
               "h1_ma20", "h1_momentum", "h1_trend", "h1_bias"]]


def merge_h1_context_into_m5(df_m5: pd.DataFrame, df_h1: pd.DataFrame) -> pd.DataFrame:
    """Merge H1 context into M5 using merge_asof (backward alignment)."""
    h1 = build_h1_context(df_h1)
    return pd.merge_asof(
        df_m5.sort_values("time"),
        h1.sort_values("time"),
        on="time",
        direction="backward"
    )


def build_zones(df: pd.DataFrame) -> pd.DataFrame:
    """Support/resistance zones."""
    out = df.copy()
    out["zone_high_20"] = out["high"].rolling(20).max()
    out["zone_low_20"] = out["low"].rolling(20).min()
    out["zone_high_50"] = out["high"].rolling(50).max()
    out["zone_low_50"] = out["low"].rolling(50).min()
    threshold = out["atr"].mean() * 0.3
    out["near_support"] = (abs(out["close"] - out["zone_low_20"]) <= threshold).astype(int)
    out["near_resistance"] = (abs(out["close"] - out["zone_high_20"]) <= threshold).astype(int)
    out["major_support"] = (abs(out["close"] - out["zone_low_50"]) <= threshold * 2).astype(int)
    out["major_resistance"] = (abs(out["close"] - out["zone_high_50"]) <= threshold * 2).astype(int)
    return out


def build_indicator_confirmations(df: pd.DataFrame) -> pd.DataFrame:
    """Add momentum, pullback, reversal, and volume confirmation flags."""
    out = df.copy()
    out["pullback_depth_atr"] = (out["close"] - out["ema21"]).abs() / out["atr"].replace(0, np.nan)
    out["deep_pullback"] = (out["pullback_depth_atr"] > 1.8).astype(int)
    out["bull_trend_quality"] = (
        (out["trend"] == "BULLISH") &
        (out["ema8"] > out["ema21"]) &
        (out["ema21"] > out["ma50"]) &
        (out["ema_slope"] > 0)
    ).astype(int)
    out["bear_trend_quality"] = (
        (out["trend"] == "BEARISH") &
        (out["ema8"] < out["ema21"]) &
        (out["ema21"] < out["ma50"]) &
        (out["ema_slope"] < 0)
    ).astype(int)
    out["bull_momentum_confirm"] = (
        (out["macd_hist"] > out["macd_hist"].shift(1)) &
        (out["macd_hist"] > 0) &
        (out["rsi"].between(38, 68))
    ).astype(int)
    out["bear_momentum_confirm"] = (
        (out["macd_hist"] < out["macd_hist"].shift(1)) &
        (out["macd_hist"] < 0) &
        (out["rsi"].between(32, 62))
    ).astype(int)
    out["bull_reversal_confirm"] = (
        (out["rsi"] > out["rsi"].shift(1)) &
        (out["macd_hist"] > out["macd_hist"].shift(1)) &
        (out["lower_wick"] > out["body"]) &
        (out["close"] > out["open"])
    ).astype(int)
    out["bear_reversal_confirm"] = (
        (out["rsi"] < out["rsi"].shift(1)) &
        (out["macd_hist"] < out["macd_hist"].shift(1)) &
        (out["upper_wick"] > out["body"]) &
        (out["close"] < out["open"])
    ).astype(int)
    out["bull_volume_confirm"] = (
        (out["volume_ratio"] >= 1.05) &
        (out["close"] > out["open"]) &
        (out["tick_volume"] > out["tick_volume"].shift(1))
    ).astype(int)
    out["bear_volume_confirm"] = (
        (out["volume_ratio"] >= 1.05) &
        (out["close"] < out["open"]) &
        (out["tick_volume"] > out["tick_volume"].shift(1))
    ).astype(int)
    out["bull_continuation_confirm"] = (
        (out["bull_trend_quality"] == 1) &
        (out["pullback_depth_atr"] <= 1.8) &
        ((out["bull_momentum_confirm"] == 1) | (out["bull_volume_confirm"] == 1))
    ).astype(int)
    out["bear_continuation_confirm"] = (
        (out["bear_trend_quality"] == 1) &
        (out["pullback_depth_atr"] <= 1.8) &
        ((out["bear_momentum_confirm"] == 1) | (out["bear_volume_confirm"] == 1))
    ).astype(int)
    out["bull_trap_risk"] = (
        (out["deep_pullback"] == 1) &
        (out["bull_momentum_confirm"] == 0) &
        (out["bull_reversal_confirm"] == 0)
    ).astype(int)
    out["bear_trap_risk"] = (
        (out["deep_pullback"] == 1) &
        (out["bear_momentum_confirm"] == 0) &
        (out["bear_reversal_confirm"] == 0)
    ).astype(int)
    out["bull_confirmation_count"] = (
        out["bull_trend_quality"] + out["bull_momentum_confirm"] +
        out["bull_reversal_confirm"] + out["bull_volume_confirm"]
    )
    out["bear_confirmation_count"] = (
        out["bear_trend_quality"] + out["bear_momentum_confirm"] +
        out["bear_reversal_confirm"] + out["bear_volume_confirm"]
    )
    return out


def build_candlestick_confirmations(df: pd.DataFrame) -> pd.DataFrame:
    """Detect high-value trigger candles for SMC zones."""
    out = df.copy()
    body = out["body"].replace(0, np.nan)
    candle_range = out["candle_range"].replace(0, np.nan)
    body_ratio = out["body"] / candle_range
    lower_wick_ratio = out["lower_wick"] / candle_range
    upper_wick_ratio = out["upper_wick"] / candle_range

    prev_bear = out["close"].shift(1) < out["open"].shift(1)
    prev_bull = out["close"].shift(1) > out["open"].shift(1)
    curr_bull = out["close"] > out["open"]
    curr_bear = out["close"] < out["open"]

    out["pattern_doji"] = (body_ratio <= 0.12).fillna(False).astype(int)
    out["pattern_hammer"] = (
        (lower_wick_ratio >= 0.55) &
        (upper_wick_ratio <= 0.25) &
        (body_ratio <= 0.35)
    ).fillna(False).astype(int)
    out["pattern_inverted_hammer"] = (
        (upper_wick_ratio >= 0.55) &
        (lower_wick_ratio <= 0.25) &
        (body_ratio <= 0.35)
    ).fillna(False).astype(int)
    out["pattern_shooting_star"] = (
        (upper_wick_ratio >= 0.55) &
        (lower_wick_ratio <= 0.25) &
        curr_bear
    ).fillna(False).astype(int)
    out["pattern_bull_engulfing"] = (
        prev_bear & curr_bull &
        (out["open"] <= out["close"].shift(1)) &
        (out["close"] >= out["open"].shift(1))
    ).fillna(False).astype(int)
    out["pattern_bear_engulfing"] = (
        prev_bull & curr_bear &
        (out["open"] >= out["close"].shift(1)) &
        (out["close"] <= out["open"].shift(1))
    ).fillna(False).astype(int)
    out["pattern_morning_star"] = (
        (out["close"].shift(2) < out["open"].shift(2)) &
        ((out["close"].shift(1) - out["open"].shift(1)).abs() < out["body"].shift(2) * 0.45) &
        curr_bull &
        (out["close"] > (out["open"].shift(2) + out["close"].shift(2)) / 2)
    ).fillna(False).astype(int)
    out["pattern_evening_star"] = (
        (out["close"].shift(2) > out["open"].shift(2)) &
        ((out["close"].shift(1) - out["open"].shift(1)).abs() < out["body"].shift(2) * 0.45) &
        curr_bear &
        (out["close"] < (out["open"].shift(2) + out["close"].shift(2)) / 2)
    ).fillna(False).astype(int)
    out["pattern_marubozu_bull"] = ((body_ratio >= 0.85) & curr_bull).fillna(False).astype(int)
    out["pattern_marubozu_bear"] = ((body_ratio >= 0.85) & curr_bear).fillna(False).astype(int)

    out["bull_candle_score"] = 0
    out["bear_candle_score"] = 0
    out.loc[out["pattern_hammer"] == 1, "bull_candle_score"] += 3
    out.loc[out["pattern_bull_engulfing"] == 1, "bull_candle_score"] += 3
    out.loc[out["pattern_morning_star"] == 1, "bull_candle_score"] += 4
    out.loc[out["pattern_inverted_hammer"] == 1, "bull_candle_score"] += 2
    out.loc[out["pattern_marubozu_bull"] == 1, "bull_candle_score"] += 2
    out.loc[out["pattern_doji"] == 1, "bull_candle_score"] += 1

    out.loc[out["pattern_shooting_star"] == 1, "bear_candle_score"] += 3
    out.loc[out["pattern_bear_engulfing"] == 1, "bear_candle_score"] += 3
    out.loc[out["pattern_evening_star"] == 1, "bear_candle_score"] += 4
    out.loc[out["pattern_inverted_hammer"] == 1, "bear_candle_score"] += 1
    out.loc[out["pattern_marubozu_bear"] == 1, "bear_candle_score"] += 2
    out.loc[out["pattern_doji"] == 1, "bear_candle_score"] += 1

    out["bull_candle_confirm"] = (
        (out["bull_candle_score"] >= 3) |
        ((out["bull_candle_score"] >= 2) & ((out["bull_ob_retest"] == 1) | (out["bull_fvg_retest"] == 1)))
    ).astype(int)
    out["bear_candle_confirm"] = (
        (out["bear_candle_score"] >= 3) |
        ((out["bear_candle_score"] >= 2) & ((out["bear_ob_retest"] == 1) | (out["bear_fvg_retest"] == 1)))
    ).astype(int)
    out["bull_pattern_name"] = "NONE"
    out["bear_pattern_name"] = "NONE"
    out.loc[out["pattern_doji"] == 1, "bull_pattern_name"] = "Doji"
    out.loc[out["pattern_inverted_hammer"] == 1, "bull_pattern_name"] = "InvertedHammer"
    out.loc[out["pattern_hammer"] == 1, "bull_pattern_name"] = "Hammer"
    out.loc[out["pattern_bull_engulfing"] == 1, "bull_pattern_name"] = "BullEngulfing"
    out.loc[out["pattern_morning_star"] == 1, "bull_pattern_name"] = "MorningStar"
    out.loc[out["pattern_marubozu_bull"] == 1, "bull_pattern_name"] = "BullMarubozu"
    out.loc[out["pattern_doji"] == 1, "bear_pattern_name"] = "Doji"
    out.loc[out["pattern_inverted_hammer"] == 1, "bear_pattern_name"] = "InvertedHammer"
    out.loc[out["pattern_shooting_star"] == 1, "bear_pattern_name"] = "ShootingStar"
    out.loc[out["pattern_bear_engulfing"] == 1, "bear_pattern_name"] = "BearEngulfing"
    out.loc[out["pattern_evening_star"] == 1, "bear_pattern_name"] = "EveningStar"
    out.loc[out["pattern_marubozu_bear"] == 1, "bear_pattern_name"] = "BearMarubozu"
    return out


def build_smc_features(df_in: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Build SMC-style structure, liquidity, FVG, and order-block features."""
    out = df_in.sort_values("time").reset_index(drop=True).copy()
    p = prefix
    swing_window = 2
    atr_buffer = out.get("atr", compute_atr(out, 14)).fillna(0).rolling(20).mean().fillna(0) * 0.05

    swing_high_raw = (
        (out["high"] > out["high"].shift(1)) &
        (out["high"] > out["high"].shift(2)) &
        (out["high"] >= out["high"].shift(-1)) &
        (out["high"] >= out["high"].shift(-2))
    )
    swing_low_raw = (
        (out["low"] < out["low"].shift(1)) &
        (out["low"] < out["low"].shift(2)) &
        (out["low"] <= out["low"].shift(-1)) &
        (out["low"] <= out["low"].shift(-2))
    )

    # A swing is tradable only after the right-side candles have printed.
    out[f"{p}swing_high"] = swing_high_raw.shift(swing_window, fill_value=False).astype(int)
    out[f"{p}swing_low"] = swing_low_raw.shift(swing_window, fill_value=False).astype(int)
    confirmed_high = out["high"].where(swing_high_raw).shift(swing_window)
    confirmed_low = out["low"].where(swing_low_raw).shift(swing_window)
    out[f"{p}prev_high"] = confirmed_high.ffill()
    out[f"{p}prev_low"] = confirmed_low.ffill()
    prior_high = out[f"{p}prev_high"].shift(1)
    prior_low = out[f"{p}prev_low"].shift(1)

    out[f"{p}bos_up"] = (out["close"] > prior_high + atr_buffer).fillna(False).astype(int)
    out[f"{p}bos_down"] = (out["close"] < prior_low - atr_buffer).fillna(False).astype(int)
    bias = np.select(
        [out[f"{p}bos_up"].eq(1), out[f"{p}bos_down"].eq(1)],
        ["BULLISH", "BEARISH"],
        default=None,
    )
    out[f"{p}structure_bias"] = pd.Series(bias, index=out.index).ffill().fillna("NEUTRAL")
    prev_bias = out[f"{p}structure_bias"].shift(1).fillna("NEUTRAL")
    out[f"{p}choch_up"] = ((out[f"{p}bos_up"] == 1) & (prev_bias == "BEARISH")).astype(int)
    out[f"{p}choch_down"] = ((out[f"{p}bos_down"] == 1) & (prev_bias == "BULLISH")).astype(int)

    body_avg = out["body"].rolling(20).mean() if "body" in out else (out["close"] - out["open"]).abs().rolling(20).mean()
    range_avg = out["candle_range"].rolling(20).mean() if "candle_range" in out else (out["high"] - out["low"]).rolling(20).mean()
    body = out["body"] if "body" in out else (out["close"] - out["open"]).abs()
    candle_range = out["candle_range"] if "candle_range" in out else out["high"] - out["low"]
    bull_displacement = (out["close"] > out["open"]) & (body > body_avg * 1.4) & (candle_range > range_avg * 1.1)
    bear_displacement = (out["close"] < out["open"]) & (body > body_avg * 1.4) & (candle_range > range_avg * 1.1)
    out[f"{p}bull_displacement"] = bull_displacement.fillna(False).astype(int)
    out[f"{p}bear_displacement"] = bear_displacement.fillna(False).astype(int)

    bull_fvg = out["low"] > out["high"].shift(2)
    bear_fvg = out["high"] < out["low"].shift(2)
    out[f"{p}bull_fvg"] = bull_fvg.fillna(False).astype(int)
    out[f"{p}bear_fvg"] = bear_fvg.fillna(False).astype(int)
    out[f"{p}bull_fvg_low"] = out["high"].shift(2).where(bull_fvg).ffill().shift(1)
    out[f"{p}bull_fvg_high"] = out["low"].where(bull_fvg).ffill().shift(1)
    out[f"{p}bear_fvg_low"] = out["high"].where(bear_fvg).ffill().shift(1)
    out[f"{p}bear_fvg_high"] = out["low"].shift(2).where(bear_fvg).ffill().shift(1)

    bull_ob = bull_displacement & (out["close"].shift(1) < out["open"].shift(1))
    bear_ob = bear_displacement & (out["close"].shift(1) > out["open"].shift(1))
    out[f"{p}bull_ob"] = bull_ob.fillna(False).astype(int)
    out[f"{p}bear_ob"] = bear_ob.fillna(False).astype(int)
    out[f"{p}bull_ob_low"] = out["low"].shift(1).where(bull_ob).ffill().shift(1)
    out[f"{p}bull_ob_high"] = out["high"].shift(1).where(bull_ob).ffill().shift(1)
    out[f"{p}bear_ob_low"] = out["low"].shift(1).where(bear_ob).ffill().shift(1)
    out[f"{p}bear_ob_high"] = out["high"].shift(1).where(bear_ob).ffill().shift(1)

    out[f"{p}bull_liquidity_sweep"] = ((out["low"] < prior_low) & (out["close"] > prior_low)).fillna(False).astype(int)
    out[f"{p}bear_liquidity_sweep"] = ((out["high"] > prior_high) & (out["close"] < prior_high)).fillna(False).astype(int)
    out[f"{p}bull_fvg_retest"] = (
        (out["low"] <= out[f"{p}bull_fvg_high"]) &
        (out["close"] >= out[f"{p}bull_fvg_low"])
    ).fillna(False).astype(int)
    out[f"{p}bear_fvg_retest"] = (
        (out["high"] >= out[f"{p}bear_fvg_low"]) &
        (out["close"] <= out[f"{p}bear_fvg_high"])
    ).fillna(False).astype(int)
    out[f"{p}bull_ob_retest"] = (
        (out["low"] <= out[f"{p}bull_ob_high"]) &
        (out["close"] >= out[f"{p}bull_ob_low"])
    ).fillna(False).astype(int)
    out[f"{p}bear_ob_retest"] = (
        (out["high"] >= out[f"{p}bear_ob_low"]) &
        (out["close"] <= out[f"{p}bear_ob_high"])
    ).fillna(False).astype(int)

    out[f"{p}in_discount"] = (out["close"] <= (prior_high + prior_low) / 2).fillna(False).astype(int)
    out[f"{p}in_premium"] = (out["close"] >= (prior_high + prior_low) / 2).fillna(False).astype(int)
    out[f"{p}smc_buy_setup"] = (
        ((out[f"{p}bull_ob_retest"] == 1) | (out[f"{p}bull_fvg_retest"] == 1) | (out[f"{p}bull_liquidity_sweep"] == 1)) &
        ((out[f"{p}structure_bias"] == "BULLISH") | (out[f"{p}choch_up"] == 1)) &
        (out[f"{p}in_discount"] == 1)
    ).astype(int)
    out[f"{p}smc_sell_setup"] = (
        ((out[f"{p}bear_ob_retest"] == 1) | (out[f"{p}bear_fvg_retest"] == 1) | (out[f"{p}bear_liquidity_sweep"] == 1)) &
        ((out[f"{p}structure_bias"] == "BEARISH") | (out[f"{p}choch_down"] == 1)) &
        (out[f"{p}in_premium"] == 1)
    ).astype(int)
    return out


def build_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """Build signal scoring from multiple factors."""
    out = df.copy()
    out["score"] = 0
    out["smc_score"] = 0
    out["setup_type"] = "NONE"

    buy_smc = (
        (out["smc_buy_setup"] == 1) &
        (out["h1_bias"] == "BULLISH") &
        ((out["trend"] == "BULLISH") | (out["choch_up"] == 1))
    )
    sell_smc = (
        (out["smc_sell_setup"] == 1) &
        (out["h1_bias"] == "BEARISH") &
        ((out["trend"] == "BEARISH") | (out["choch_down"] == 1))
    )

    out.loc[out["bull_ob_retest"] == 1, "smc_score"] += 25
    out.loc[out["bear_ob_retest"] == 1, "smc_score"] += 25
    out.loc[out["bull_fvg_retest"] == 1, "smc_score"] += 20
    out.loc[out["bear_fvg_retest"] == 1, "smc_score"] += 20
    out.loc[out["bull_liquidity_sweep"] == 1, "smc_score"] += 20
    out.loc[out["bear_liquidity_sweep"] == 1, "smc_score"] += 20
    out.loc[out["bos_up"] == 1, "smc_score"] += 10
    out.loc[out["bos_down"] == 1, "smc_score"] += 10
    out.loc[out["choch_up"] == 1, "smc_score"] += 15
    out.loc[out["choch_down"] == 1, "smc_score"] += 15
    out.loc[out["bull_displacement"] == 1, "smc_score"] += 10
    out.loc[out["bear_displacement"] == 1, "smc_score"] += 10
    out.loc[out["h1_bias"].isin(["BULLISH", "BEARISH"]), "smc_score"] += 10
    out.loc[(out["in_discount"] == 1) | (out["in_premium"] == 1), "smc_score"] += 5
    out.loc[out["bull_continuation_confirm"] == 1, "smc_score"] += 15
    out.loc[out["bear_continuation_confirm"] == 1, "smc_score"] += 15
    out.loc[out["bull_reversal_confirm"] == 1, "smc_score"] += 10
    out.loc[out["bear_reversal_confirm"] == 1, "smc_score"] += 10
    out.loc[out["bull_volume_confirm"] == 1, "smc_score"] += 10
    out.loc[out["bear_volume_confirm"] == 1, "smc_score"] += 10
    out.loc[out["bull_momentum_confirm"] == 1, "smc_score"] += 10
    out.loc[out["bear_momentum_confirm"] == 1, "smc_score"] += 10
    out.loc[out["bull_candle_confirm"] == 1, "smc_score"] += out["bull_candle_score"] * 2
    out.loc[out["bear_candle_confirm"] == 1, "smc_score"] += out["bear_candle_score"] * 2
    out.loc[out["bull_trap_risk"] == 1, "smc_score"] -= 15
    out.loc[out["bear_trap_risk"] == 1, "smc_score"] -= 15

    # Trend alignment
    out.loc[out["trend"] == "BULLISH", "score"] += 15
    out.loc[out["trend"] == "BEARISH", "score"] += 15
    # BOS confluence
    out.loc[out["bos_up"] == 1, "score"] += 10
    out.loc[out["bos_down"] == 1, "score"] += 10
    # Support/resistance
    out.loc[out["near_support"] == 1, "score"] += 15
    out.loc[out["near_resistance"] == 1, "score"] += 15
    out.loc[out["major_support"] == 1, "score"] += 10
    out.loc[out["major_resistance"] == 1, "score"] += 10
    # Market state
    out.loc[out["market_state"] == "TRENDING", "score"] += 12
    out.loc[out["market_state"] == "RANGING", "score"] += 6
    out.loc[out["market_state"] == "VOLATILE", "score"] += 3
    # RSI extremes
    out.loc[out["rsi"] < 30, "score"] += 8
    out.loc[out["rsi"] > 70, "score"] += 8
    # Volume confirmation
    out.loc[out["volume_spike"] == 1, "score"] += 7
    # EMA slope
    out.loc[out["ema_slope"] > 0, "score"] += 5
    out.loc[out["ema_slope"] < 0, "score"] += 5
    # Candle wicks (rejection)
    out.loc[out["lower_wick"] > out["body"], "score"] += 8
    out.loc[out["upper_wick"] > out["body"], "score"] += 8
    # ATR expansion (momentum)
    out.loc[out["atr_expansion"] == 1, "score"] += 5
    # H1 alignment
    out["h1_alignment"] = 0
    bullish_align = (out["trend"] == "BULLISH") & (out["h1_bias"] == "BULLISH")
    bearish_align = (out["trend"] == "BEARISH") & (out["h1_bias"] == "BEARISH")
    out.loc[bullish_align | bearish_align, "h1_alignment"] = 1
    out.loc[out["h1_alignment"] == 1, "score"] += 10
    # Session filter (London/NY) - only trade during session hours
    out.loc[out["hour"].between(8, 21), "score"] += 5
    # Final signal classification
    out["signal"] = "NO_TRADE"
    out["bias"] = "NONE"
    out.loc[out["score"] >= 75, "signal"] = "A_SETUP"
    out.loc[(out["score"] >= 60) & (out["score"] < 75), "signal"] = "B_SETUP"
    out.loc[(out["score"] >= 45) & (out["score"] < 60), "signal"] = "C_SETUP"
    buy_bias = (out["near_support"] == 1) & (out["trend"] == "BULLISH")
    sell_bias = (out["near_resistance"] == 1) & (out["trend"] == "BEARISH")
    out.loc[buy_bias, "bias"] = "BUY"
    out.loc[sell_bias, "bias"] = "SELL"
    confirmed_buy = buy_smc
    confirmed_sell = sell_smc
    out.loc[confirmed_buy & (out["bull_continuation_confirm"] == 1), "setup_type"] = "CONTINUATION"
    out.loc[confirmed_sell & (out["bear_continuation_confirm"] == 1), "setup_type"] = "CONTINUATION"
    out.loc[confirmed_buy & (out["bull_reversal_confirm"] == 1) & (out["setup_type"] == "NONE"), "setup_type"] = "REVERSAL"
    out.loc[confirmed_sell & (out["bear_reversal_confirm"] == 1) & (out["setup_type"] == "NONE"), "setup_type"] = "REVERSAL"
    out.loc[confirmed_buy & (out["bull_candle_confirm"] == 1) & (out["deep_pullback"] == 1) & (out["setup_type"] == "NONE"), "setup_type"] = "DEEP_PULLBACK"
    out.loc[confirmed_sell & (out["bear_candle_confirm"] == 1) & (out["deep_pullback"] == 1) & (out["setup_type"] == "NONE"), "setup_type"] = "DEEP_PULLBACK"
    out.loc[confirmed_buy & (out["setup_type"] == "NONE"), "setup_type"] = "RETEST"
    out.loc[confirmed_sell & (out["setup_type"] == "NONE"), "setup_type"] = "RETEST"
    out.loc[confirmed_buy & (out["smc_score"] >= 45), "signal"] = "SMC_SETUP"
    out.loc[confirmed_sell & (out["smc_score"] >= 45), "signal"] = "SMC_SETUP"
    out.loc[confirmed_buy & (out["smc_score"] >= 45), "bias"] = "BUY"
    out.loc[confirmed_sell & (out["smc_score"] >= 45), "bias"] = "SELL"
    # Set signals to NO_TRADE outside session hours (after classification)
    out.loc[~out["hour"].between(8, 21), "signal"] = "NO_TRADE"
    out.loc[~out["hour"].between(8, 21), "bias"] = "NONE"
    out["confirm_score"] = out["score"]
    return out


def run_full_pipeline(df_m5: pd.DataFrame, df_h1: pd.DataFrame) -> pd.DataFrame:
    """Run the complete feature pipeline on M5 and H1 data."""
    features = build_m5_features(df_m5)
    with_smc = build_smc_features(features)
    with_h1 = merge_h1_context_into_m5(with_smc, df_h1)
    with_zones = build_zones(with_h1)
    with_confirmations = build_indicator_confirmations(with_zones)
    with_candles = build_candlestick_confirmations(with_confirmations)
    with_signals = build_scoring(with_candles)
    return with_signals


def prepare_backtest_data(symbols: list = None, data_dir: str = "data/clean"):
    """Load clean CSV data and run pipeline for all symbols."""
    if symbols is None:
        symbols = ["US30", "NAS100"]
    data_path = Path(data_dir)
    results = {}
    for symbol in symbols:
        print(f"\nPreparing backtest data for {symbol}...")
        m5_path = data_path / f"{symbol}_m5_clean.csv"
        h1_path = data_path / f"{symbol}_h1_clean.csv"
        if not m5_path.exists() or not h1_path.exists():
            print(f"  Missing data files for {symbol}. Run data extraction first.")
            continue
        df_m5 = pd.read_csv(m5_path, parse_dates=["time"])
        df_h1 = pd.read_csv(h1_path, parse_dates=["time"])
        print(f"  M5: {len(df_m5):,} rows | H1: {len(df_h1):,} rows")
        pipeline_df = run_full_pipeline(df_m5, df_h1)
        out_path = Path("data/pipeline")
        out_path.mkdir(parents=True, exist_ok=True)
        pipeline_df.to_csv(out_path / f"{symbol}_pipeline.csv", index=False)
        signals = pipeline_df[pipeline_df["signal"] != "NO_TRADE"]
        print(f"  Pipeline: {len(pipeline_df):,} rows")
        print(f"  Signals found: {len(signals)}")
        print(f"  A_SETUP: {(pipeline_df['signal'] == 'A_SETUP').sum()}")
        print(f"  B_SETUP: {(pipeline_df['signal'] == 'B_SETUP').sum()}")
        print(f"  C_SETUP: {(pipeline_df['signal'] == 'C_SETUP').sum()}")
        print(f"  SMC_SETUP: {(pipeline_df['signal'] == 'SMC_SETUP').sum()}")
        results[symbol] = pipeline_df
    return results
