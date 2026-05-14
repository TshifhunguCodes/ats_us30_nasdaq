# ═══════════════════════════════════════════════════════════════════
#  core/signal_engine.py  —  Multi-TF Sniper Signal Engine
#
#  SCALP (M5):
#    H4 trend → M15 confluence → M5 sniper entry candle
#    Score 0-10, needs ≥ MIN_SCORE_SCALP
#
#  SWING (H1):
#    H4 trend → H1 structure → H1 swing-to-swing entry
#    Score 0-10, needs ≥ MIN_SCORE_SWING
#
#  Signal is emitted INSTANTLY via Telegram before order placement.
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
import pandas as pd

from core.indicators import compute_all
from core.market_structure import MarketStructure, TrendState, PriceAction
from config.settings import (TF, MIN_SCORE_SCALP, MIN_SCORE_SWING,
                              RSI_OB, RSI_OS, ADX_MIN)
from utils.logger import get_logger
from utils.time_utils import in_session

log = get_logger("SignalEngine")
_ms = MarketStructure()


@dataclass
class Signal:
    symbol:    str
    direction: str        # BUY / SELL / NONE
    mode:      str        # SCALP / SWING
    score:     int        # 0–10
    pattern:   str        # PULLBACK / RETRACEMENT / CONTINUATION / etc.
    atr:       float
    price:     float
    sl:        float = 0.0
    tp:        float = 0.0
    reason:    str   = ""
    trend:     TrendState = None
    pa:        PriceAction = None


class SignalEngine:

    def __init__(self, connector):
        self.conn = connector

    # ── Public entry points ───────────────────────────────────────

    def evaluate_scalp(self, symbol: str) -> Signal:
        """M5 scalp signal using H4 trend + M15 confluence + M5 entry."""
        none_sig = Signal(symbol, "NONE", "SCALP", 0, "NONE", 0, 0)

        # Check if in trading session
        if not in_session(symbol):
            return none_sig

        # Layer 1: H4 macro trend
        trend = self._get_trend(symbol, TF["trend"])
        if not trend or trend.direction in ("NONE", "SIDEWAYS"):
            return none_sig
        if trend.exhausted:
            log.debug(f"[{symbol}] SCALP skipped — trend exhausted")
            return none_sig

        # Layer 2: M15 confluence
        df15 = self._get_df(symbol, TF["entry"], 200)
        if df15 is None:
            return none_sig
        conf_dir, conf_score = self._m15_confluence(df15, trend.direction)
        if conf_dir == "NONE" or conf_score < 2:
            return none_sig

        # Layer 3: M5 sniper candle
        df5 = self._get_df(symbol, TF["scalp"], 150)
        if df5 is None:
            return none_sig

        pa    = _ms.analyse_price_action(df5, trend)
        entry = self._m5_sniper(df5, conf_dir, pa)
        if entry is None:
            return none_sig

        score, reason = self._score_scalp(df5, df15, trend, pa, entry)
        if score < MIN_SCORE_SCALP:
            return none_sig

        atr = float(df5["atr"].iloc[-1])
        log.info(f"[{symbol}] SCALP {entry} score={score}/10 pattern={pa.pattern} — {reason}")
        return Signal(symbol, entry, "SCALP", score, pa.pattern,
                      atr, float(df5["Close"].iloc[-1]),
                      reason=reason, trend=trend, pa=pa)

    def evaluate_swing(self, symbol: str) -> Signal:
        """H1 swing signal using H4 trend + H1 structure entry."""
        none_sig = Signal(symbol, "NONE", "SWING", 0, "NONE", 0, 0)

        # Check if in trading session
        if not in_session(symbol):
            return none_sig

        # Layer 1: H4 macro trend
        trend = self._get_trend(symbol, TF["trend"])
        if not trend or trend.direction in ("NONE", "SIDEWAYS"):
            return none_sig
        if trend.exhausted:
            log.debug(f"[{symbol}] SWING skipped — trend exhausted")
            return none_sig
        if trend.strength == "WEAK":
            log.debug(f"[{symbol}] SWING skipped — weak trend ADX={trend.adx:.1f}")
            return none_sig

        # Layer 2: H1 structure
        df1h = self._get_df(symbol, TF["swing"], 300)
        if df1h is None:
            return none_sig

        pa    = _ms.analyse_price_action(df1h, trend)
        entry = self._h1_swing_entry(df1h, trend, pa)
        if entry is None:
            return none_sig

        score, reason = self._score_swing(df1h, trend, pa, entry)
        if score < MIN_SCORE_SWING:
            return none_sig

        atr = float(df1h["atr"].iloc[-1])
        log.info(f"[{symbol}] SWING {entry} score={score}/10 pattern={pa.pattern} — {reason}")
        return Signal(symbol, entry, "SWING", score, pa.pattern,
                      atr, float(df1h["Close"].iloc[-1]),
                      reason=reason, trend=trend, pa=pa)

    # ── Sniper entry logic ────────────────────────────────────────

    def _m5_sniper(self, df: pd.DataFrame, direction: str,
                   pa: PriceAction) -> Optional[str]:
        """
        Sniper M5 candle: the single best bar to enter.
        Requires the pattern to be valid AND a trigger candle.
        """
        if not pa.valid_entry:
            return None

        r  = df.iloc[-1]
        r1 = df.iloc[-2]

        if direction == "BUY":
            # Bullish engulfing OR pin bar with lower wick > 2× body
            engulfing  = (int(r["bull"]) == 1 and
                          float(r["Close"]) > float(r1["Open"]) and
                          float(r["Open"])  < float(r1["Close"]))
            pin_bar    = (float(r["lower_wick"]) > 2 * float(r["body"]) and
                          float(r["body"]) > 0)
            macd_cross = (float(r1["macd_hist"]) < 0 < float(r["macd_hist"]))
            momentum   = float(r["macd_hist"]) > 0 and float(r["rsi"]) > 45

            if engulfing or pin_bar or macd_cross or momentum:
                return "BUY"

        else:  # SELL
            engulfing  = (int(r["bull"]) == 0 and
                          float(r["Close"]) < float(r1["Open"]) and
                          float(r["Open"])  > float(r1["Close"]))
            pin_bar    = (float(r["upper_wick"]) > 2 * float(r["body"]) and
                          float(r["body"]) > 0)
            macd_cross = (float(r1["macd_hist"]) > 0 > float(r["macd_hist"]))
            momentum   = float(r["macd_hist"]) < 0 and float(r["rsi"]) < 55

            if engulfing or pin_bar or macd_cross or momentum:
                return "SELL"

        return None

    def _h1_swing_entry(self, df: pd.DataFrame,
                         trend: TrendState,
                         pa: PriceAction) -> Optional[str]:
        """
        H1 swing entry: price has pulled back to a swing level / Fib zone,
        shows reversal candle, and MACD confirms direction.
        """
        if not pa.valid_entry:
            return None

        r  = df.iloc[-1]
        r1 = df.iloc[-2]
        direction = pa.direction

        if direction == "BUY":
            # Price near swing low or EMA50, bouncing
            near_support = float(r["Close"]) <= float(r["ema50"]) * 1.005
            bounce       = (int(r["bull"]) == 1 and
                            float(r["body_pct"]) > 0.35)
            macd_turn    = float(r["macd_hist"]) > float(r1["macd_hist"])
            adx_ok       = float(r["adx"]) >= ADX_MIN
            if (near_support or pa.pattern in
                    ("PULLBACK","RETRACEMENT","DEEP_RETRACE")):
                if bounce and macd_turn:
                    return "BUY"

        else:  # SELL
            near_resistance = float(r["Close"]) >= float(r["ema50"]) * 0.995
            rejection        = (int(r["bull"]) == 0 and
                                float(r["body_pct"]) > 0.35)
            macd_turn        = float(r["macd_hist"]) < float(r1["macd_hist"])
            if (near_resistance or pa.pattern in
                    ("PULLBACK","RETRACEMENT","DEEP_RETRACE")):
                if rejection and macd_turn:
                    return "SELL"

        return None

    # ── M15 Confluence ────────────────────────────────────────────

    def _m15_confluence(self, df: pd.DataFrame,
                         trend_dir: str):
        r  = df.iloc[-1]
        r1 = df.iloc[-2]
        score = 0
        direction = "NONE"

        bull_checks = [
            trend_dir == "BULL",
            float(r["ema8"]) > float(r["ema21"]),
            float(r["rsi"]) > RSI_OS and float(r["rsi"]) < 65,
            float(r1["macd_hist"]) < 0 < float(r["macd_hist"]),
            float(r["stoch_k"]) > float(r["stoch_d"]) and float(r["stoch_k"]) < 80,
            float(r["Close"]) > float(r["bb_mid"]),
            float(r["adx"]) >= ADX_MIN,
        ]
        bear_checks = [
            trend_dir == "BEAR",
            float(r["ema8"]) < float(r["ema21"]),
            float(r["rsi"]) < RSI_OB and float(r["rsi"]) > 35,
            float(r1["macd_hist"]) > 0 > float(r["macd_hist"]),
            float(r["stoch_k"]) < float(r["stoch_d"]) and float(r["stoch_k"]) > 20,
            float(r["Close"]) < float(r["bb_mid"]),
            float(r["adx"]) >= ADX_MIN,
        ]

        bull_score = sum(bull_checks)
        bear_score = sum(bear_checks)

        if bull_score >= 4 and trend_dir == "BULL":
            return "BUY", bull_score
        if bear_score >= 4 and trend_dir == "BEAR":
            return "SELL", bear_score
        return "NONE", 0

    # ── Scoring ───────────────────────────────────────────────────

    def _score_scalp(self, df5, df15, trend, pa, direction):
        r5  = df5.iloc[-1]
        r15 = df15.iloc[-1]
        pts = []

        # Trend alignment (2 pts)
        if trend.direction == "BULL" and direction == "BUY":   pts.append(("Trend BUY", 2))
        if trend.direction == "BEAR" and direction == "SELL":  pts.append(("Trend SELL", 2))

        # Trend strength (1 pt)
        if trend.strength == "STRONG":   pts.append(("ADX strong", 1))
        elif trend.strength == "MODERATE": pts.append(("ADX moderate", 0))

        # Pattern quality (2 pts)
        pat_scores = {"CONTINUATION":2,"PULLBACK":2,"RETRACEMENT":1,
                      "DEEP_RETRACE":0,"REVERSAL":0}
        if pa.valid_entry:
            pts.append((pa.pattern, pat_scores.get(pa.pattern, 0)))

        # MACD (1 pt)
        if direction == "BUY"  and float(r5["macd_hist"]) > 0: pts.append(("MACD bull", 1))
        if direction == "SELL" and float(r5["macd_hist"]) < 0: pts.append(("MACD bear", 1))

        # RSI zone (1 pt)
        rsi = float(r5["rsi"])
        if direction == "BUY"  and 40 < rsi < 65: pts.append(("RSI buy zone", 1))
        if direction == "SELL" and 35 < rsi < 60: pts.append(("RSI sell zone", 1))

        # Stochastic confirmation (1 pt)
        if direction == "BUY"  and float(r5["stoch_k"]) > float(r5["stoch_d"]): pts.append(("Stoch cross up", 1))
        if direction == "SELL" and float(r5["stoch_k"]) < float(r5["stoch_d"]): pts.append(("Stoch cross dn", 1))

        # Volume spike (1 pt)
        if float(r5["vol_ratio"]) > 1.3: pts.append(("Vol spike", 1))

        # BOS (1 pt)
        if trend.bos: pts.append(("BOS", 1))

        score  = sum(p[1] for p in pts)
        reason = " | ".join(p[0] for p in pts if p[1] > 0)
        return min(score, 10), reason

    def _score_swing(self, df1h, trend, pa, direction):
        r = df1h.iloc[-1]
        pts = []

        if trend.direction == "BULL" and direction == "BUY":  pts.append(("H4 Trend BUY", 2))
        if trend.direction == "BEAR" and direction == "SELL": pts.append(("H4 Trend SELL", 2))
        if trend.strength == "STRONG": pts.append(("Strong trend", 1))

        pat_scores = {"CONTINUATION":2,"PULLBACK":2,"RETRACEMENT":2,
                      "DEEP_RETRACE":1,"REVERSAL":0}
        if pa.valid_entry:
            pts.append((pa.pattern, pat_scores.get(pa.pattern, 0)))

        if direction == "BUY"  and float(r["macd_hist"]) > 0: pts.append(("MACD bull", 1))
        if direction == "SELL" and float(r["macd_hist"]) < 0: pts.append(("MACD bear", 1))

        rsi = float(r["rsi"])
        if direction == "BUY"  and 35 < rsi < 60: pts.append(("RSI buy zone", 1))
        if direction == "SELL" and 40 < rsi < 65: pts.append(("RSI sell zone", 1))

        if trend.bos:    pts.append(("BOS confirm", 1))
        if not trend.choch: pts.append(("No CHoCH", 1))
        if float(r["adx"]) > 25: pts.append(("ADX>25", 1))

        score  = sum(p[1] for p in pts)
        reason = " | ".join(p[0] for p in pts if p[1] > 0)
        return min(score, 10), reason

    # ── Internal data fetcher ─────────────────────────────────────

    def _get_df(self, symbol: str, tf: str,
                n: int = 300) -> Optional[pd.DataFrame]:
        raw = self.conn.get_ohlcv(symbol, tf, n)
        if raw is None or len(raw) < 60:
            return None
        return compute_all(raw)

    def _get_trend(self, symbol: str, tf: str) -> Optional[TrendState]:
        df = self._get_df(symbol, tf, 300)
        if df is None:
            return None
        return _ms.analyse_trend(df)
