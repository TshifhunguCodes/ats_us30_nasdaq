# ═══════════════════════════════════════════════════════════════════
#  core/indicators.py  —  Complete indicator library
# ═══════════════════════════════════════════════════════════════════
import numpy as np
import pandas as pd
from config.settings import (EMA_FAST, EMA_SLOW, EMA_TREND, EMA_200,
                              RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
                              BB_PERIOD, BB_STD, ATR_PERIOD, ADX_PERIOD,
                              STOCH_K, STOCH_D)


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # ── Trend EMAs ────────────────────────────────────────────────
    d["ema8"]   = _ema(d.Close, EMA_FAST)
    d["ema21"]  = _ema(d.Close, EMA_SLOW)
    d["ema50"]  = _ema(d.Close, EMA_TREND)
    d["ema200"] = _ema(d.Close, EMA_200)

    # ── RSI ───────────────────────────────────────────────────────
    d["rsi"] = _rsi(d.Close, RSI_PERIOD)

    # ── MACD ──────────────────────────────────────────────────────
    d["macd"], d["macd_sig"], d["macd_hist"] = _macd(
        d.Close, MACD_FAST, MACD_SLOW, MACD_SIGNAL)

    # ── Bollinger Bands ───────────────────────────────────────────
    d["bb_mid"], d["bb_up"], d["bb_lo"] = _bollinger(d.Close, BB_PERIOD, BB_STD)
    d["bb_width"] = (d.bb_up - d.bb_lo) / d.bb_mid.replace(0, np.nan)
    d["bb_pct"]   = ((d.Close - d.bb_lo) /
                     (d.bb_up - d.bb_lo).replace(0, np.nan))

    # ── ATR ───────────────────────────────────────────────────────
    d["atr"] = _atr(d.High, d.Low, d.Close, ATR_PERIOD)

    # ── ADX + Directional Index ───────────────────────────────────
    d["adx"], d["plus_di"], d["minus_di"] = _adx(
        d.High, d.Low, d.Close, ADX_PERIOD)

    # ── Stochastic ────────────────────────────────────────────────
    d["stoch_k"], d["stoch_d"] = _stochastic(
        d.High, d.Low, d.Close, STOCH_K, STOCH_D)

    # ── Volume ────────────────────────────────────────────────────
    d["vol_sma"] = d.Volume.rolling(20).mean()
    d["vol_ratio"] = d.Volume / d.vol_sma.replace(0, np.nan)

    # ── Candle analysis ───────────────────────────────────────────
    d["body"]       = (d.Close - d.Open).abs()
    d["upper_wick"] = d.High - d[["Close","Open"]].max(axis=1)
    d["lower_wick"] = d[["Close","Open"]].min(axis=1) - d.Low
    d["candle_range"] = d.High - d.Low
    d["bull"]       = (d.Close > d.Open).astype(int)
    d["body_pct"]   = d.body / d.candle_range.replace(0, np.nan)

    # ── Structure ─────────────────────────────────────────────────
    d["hh"] = (d.High > d.High.shift(1)).astype(int)   # higher high
    d["ll"] = (d.Low  < d.Low.shift(1)).astype(int)    # lower low
    d["hl"] = (d.Low  > d.Low.shift(1)).astype(int)    # higher low
    d["lh"] = (d.High < d.High.shift(1)).astype(int)   # lower high

    # ── Swing pivot labels (5-bar) ────────────────────────────────
    d["swing_hi"] = ((d.High > d.High.shift(1)) &
                     (d.High > d.High.shift(2)) &
                     (d.High > d.High.shift(-1)) &
                     (d.High > d.High.shift(-2))).astype(int)
    d["swing_lo"] = ((d.Low < d.Low.shift(1)) &
                     (d.Low < d.Low.shift(2)) &
                     (d.Low < d.Low.shift(-1)) &
                     (d.Low < d.Low.shift(-2))).astype(int)

    return d.dropna()


# ── Primitives ────────────────────────────────────────────────────

def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def _rsi(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).rolling(n).mean()
    l = (-d.clip(upper=0)).rolling(n).mean()
    # Pure uptrend: loss=0 → RSI=100; pure downtrend: gain=0 → RSI=0
    rsi = pd.Series(
        np.where(l == 0, 100.0, 100 - 100 / (1 + g / l.replace(0, np.nan))),
        index=s.index)
    rsi[g.isna()] = np.nan   # preserve warmup NaN
    return rsi

def _macd(s, fast, slow, sig):
    fast_e = _ema(s, fast)
    slow_e = _ema(s, slow)
    line   = fast_e - slow_e
    signal = _ema(line, sig)
    return line, signal, line - signal

def _bollinger(s, n, k):
    m = s.rolling(n).mean()
    std = s.rolling(n).std()
    return m, m + k*std, m - k*std

def _atr(h, l, c, n):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean()

def _adx(h, l, c, n):
    up   = h.diff()
    down = -l.diff()
    pdm  = np.where((up > down) & (up > 0), up, 0.0)
    ndm  = np.where((down > up) & (down > 0), down, 0.0)
    at   = _atr(h, l, c, n)
    pdi  = 100 * pd.Series(pdm, index=h.index).ewm(span=n, adjust=False).mean() / at
    ndi  = 100 * pd.Series(ndm, index=h.index).ewm(span=n, adjust=False).mean() / at
    dx   = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(span=n, adjust=False).mean(), pdi, ndi

def _stochastic(h, l, c, k=14, d=3):
    lo = l.rolling(k).min()
    hi = h.rolling(k).max()
    K  = 100 * (c - lo) / (hi - lo).replace(0, np.nan)
    return K, K.rolling(d).mean()
