# ═══════════════════════════════════════════════════════════════════
#  intelligence/feature_builder.py
#  Converts raw OHLCV+indicator DataFrame into ML feature vectors.
#  Used by both supervised (RF) and RL models.
# ═══════════════════════════════════════════════════════════════════
import numpy as np
import pandas as pd
from typing import Optional


FEATURE_COLS = [
    # Normalised price position
    "rsi", "stoch_k", "stoch_d", "bb_pct",
    # Momentum
    "macd_hist_norm", "macd_sig_norm",
    # Trend structure
    "ema8_dist", "ema21_dist", "ema50_dist", "ema200_dist",
    # ADX
    "adx_norm", "plus_di_norm", "minus_di_norm",
    # Volatility
    "atr_norm", "bb_width_norm",
    # Volume
    "vol_ratio",
    # Candle character
    "body_pct", "upper_wick_norm", "lower_wick_norm", "bull",
    # Structure
    "hh", "ll", "hl", "lh",
]


def build_features(df: pd.DataFrame) -> Optional[np.ndarray]:
    """Extract and normalise a single feature vector from the last bar."""
    if len(df) < 5:
        return None
    r = df.iloc[-1]
    c = float(r["Close"])
    atr = max(float(r["atr"]), 1e-9)

    def safe(key, default=0.0):
        v = r.get(key, default)
        return float(v) if pd.notna(v) else default

    feat = [
        # RSI / stoch / BB — already 0-100 or 0-1
        safe("rsi") / 100.0,
        safe("stoch_k") / 100.0,
        safe("stoch_d") / 100.0,
        np.clip(safe("bb_pct"), -0.5, 1.5),

        # MACD normalised by ATR
        np.clip(safe("macd_hist") / atr, -5, 5),
        np.clip(safe("macd_sig")  / atr, -5, 5),

        # EMA distances (price - ema) / atr
        np.clip((c - safe("ema8"))   / atr, -10, 10),
        np.clip((c - safe("ema21"))  / atr, -10, 10),
        np.clip((c - safe("ema50"))  / atr, -10, 10),
        np.clip((c - safe("ema200")) / atr, -20, 20),

        # ADX / DI (0-100)
        safe("adx") / 100.0,
        safe("plus_di") / 100.0,
        safe("minus_di") / 100.0,

        # ATR / BB normalised
        np.clip(safe("atr") / c, 0, 0.1),
        np.clip(safe("bb_width"), 0, 0.2),

        # Volume ratio
        np.clip(safe("vol_ratio"), 0, 5),

        # Candle
        np.clip(safe("body_pct"), 0, 1),
        np.clip(safe("upper_wick") / atr, 0, 5),
        np.clip(safe("lower_wick") / atr, 0, 5),
        safe("bull"),

        # Structure flags
        safe("hh"), safe("ll"), safe("hl"), safe("lh"),
    ]

    return np.array(feat, dtype=np.float32)


def build_dataset(df: pd.DataFrame,
                  forward_bars: int = 5,
                  min_move_atr: float = 1.0) -> tuple:
    """
    Build (X, y) for supervised learning.
    Label: 1=BUY  -1=SELL  0=HOLD
    based on whether price moves forward_bars bars
    by at least min_move_atr × ATR in either direction.
    """
    rows_X, rows_y = [], []

    for i in range(len(df) - forward_bars - 1):
        sub = df.iloc[:i+1]
        feat = build_features(sub)
        if feat is None:
            continue

        atr_now  = float(df["atr"].iloc[i])
        entry    = float(df["Close"].iloc[i])
        future   = float(df["Close"].iloc[i + forward_bars])
        move     = future - entry
        threshold = atr_now * min_move_atr

        if move >= threshold:
            label = 1
        elif move <= -threshold:
            label = -1
        else:
            label = 0

        rows_X.append(feat)
        rows_y.append(label)

    if not rows_X:
        return np.array([]), np.array([])

    return np.array(rows_X, dtype=np.float32), np.array(rows_y, dtype=np.int32)
