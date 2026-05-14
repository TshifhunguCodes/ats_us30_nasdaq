# ═══════════════════════════════════════════════════════════════════
#  core/market_structure.py
#
#  Detects everything a human trader reads on a chart:
#    • Trend direction + strength
#    • Trend exhaustion (RSI divergence, BB overextension, vol fade)
#    • PULLBACK  vs  RETRACEMENT  (explicitly differentiated)
#    • Continuation setups
#    • Swing-to-swing entries (H1)
#    • Volatile trend conditions
#    • Structure breaks (BOS / CHoCH)
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from utils.logger import get_logger

log = get_logger("MarketStructure")


# ── Data classes ─────────────────────────────────────────────────

@dataclass
class TrendState:
    direction:  str   = "NONE"      # BULL / BEAR / SIDEWAYS
    strength:   str   = "WEAK"      # WEAK / MODERATE / STRONG
    adx:        float = 0.0
    phase:      str   = "NONE"      # IMPULSE / CORRECTIVE / EXHAUSTED
    exhausted:  bool  = False
    volatile:   bool  = False
    bos:        bool  = False       # Break of Structure (momentum)
    choch:      bool  = False       # Change of Character (possible reversal)
    notes:      list  = field(default_factory=list)


@dataclass
class PriceAction:
    """
    PULLBACK     — shallow (< 38.2 %), fast (1–3 candles), EMA8/21 bounce
    RETRACEMENT  — deeper (38.2–61.8 %), multi-candle, Fib level test
    DEEP_RETRACE — 61.8–78.6 %, last-chance continuation zone
    CONTINUATION — price already resuming trend, momentum entry
    REVERSAL     — > 78.6 % or structure broken
    """
    pattern:     str   = "NONE"
    depth_pct:   float = 0.0
    fib_level:   str   = ""
    valid_entry: bool  = False
    direction:   str   = "NONE"
    entry_price: float = 0.0
    swing_hi:    float = 0.0
    swing_lo:    float = 0.0
    notes:       list  = field(default_factory=list)


@dataclass
class SwingLevel:
    price:     float
    kind:      str    # HI / LO
    bar_index: int
    confirmed: bool = False


# ── Main analyser ────────────────────────────────────────────────

class MarketStructure:

    # ── Trend analysis ────────────────────────────────────────────

    def analyse_trend(self, df: pd.DataFrame) -> TrendState:
        ts = TrendState()
        if len(df) < 60:
            return ts

        r   = df.iloc[-1]
        r5  = df.iloc[-5:]

        adx_val = float(r.get("adx", 0))
        ts.adx  = adx_val

        # ── Direction from EMA stack ──────────────────────────
        bull_stack  = r["ema8"] > r["ema21"] > r["ema50"]
        bear_stack  = r["ema8"] < r["ema21"] < r["ema50"]
        above_200   = r["Close"] > r["ema200"]
        below_200   = r["Close"] < r["ema200"]

        if bull_stack and above_200:
            ts.direction = "BULL"
        elif bear_stack and below_200:
            ts.direction = "BEAR"
        elif bull_stack:
            ts.direction = "BULL"
            ts.notes.append("Below EMA200 — weakened bull")
        elif bear_stack:
            ts.direction = "BEAR"
            ts.notes.append("Above EMA200 — weakened bear")
        else:
            ts.direction = "SIDEWAYS"
            ts.notes.append("No EMA stack — ranging")

        # ── Strength ──────────────────────────────────────────
        if adx_val >= 35:
            ts.strength = "STRONG"
        elif adx_val >= 20:
            ts.strength = "MODERATE"
        else:
            ts.strength = "WEAK"
            ts.notes.append(f"ADX={adx_val:.1f} — weak trend")

        # ── Volatility (ATR spike) ─────────────────────────────
        atr_now  = float(r["atr"])
        atr_avg  = float(df["atr"].rolling(20).mean().iloc[-1])
        if atr_now > atr_avg * 1.7:
            ts.volatile = True
            ts.notes.append(f"Volatile: ATR {atr_now:.2f} vs avg {atr_avg:.2f}")

        # ── Phase + exhaustion ────────────────────────────────
        ts.phase, ts.exhausted = self._detect_phase(df, ts.direction)

        # ── Break of Structure / CHoCH ────────────────────────
        ts.bos, ts.choch = self._detect_structure_breaks(df, ts.direction)

        return ts

    # ── Price-action pattern ──────────────────────────────────────

    def analyse_price_action(self, df: pd.DataFrame,
                              trend: TrendState) -> PriceAction:
        pa = PriceAction()
        if trend.direction in ("NONE", "SIDEWAYS") or len(df) < 30:
            return pa

        shi, slo = self._find_swing_points(df)
        if shi is None or slo is None:
            return pa

        pa.swing_hi = shi
        pa.swing_lo = slo
        close       = float(df["Close"].iloc[-1])
        r           = df.iloc[-1]
        r1          = df.iloc[-2]
        leg         = shi - slo

        if leg <= 0:
            return pa

        if trend.direction == "BULL":
            retrace    = shi - close
            depth_pct  = retrace / leg * 100
            pa.direction    = "BUY"
            pa.entry_price  = close
            pa.depth_pct    = round(depth_pct, 1)
            pa.fib_level    = _fib_label(depth_pct)

            if depth_pct <= 0:
                # Price is making new highs — momentum continuation
                pa.pattern     = "CONTINUATION"
                pa.valid_entry = (adx_ok(r) and
                                  float(r["macd_hist"]) > 0 and
                                  float(r["rsi"]) < 72)

            elif depth_pct <= 23.6:
                # PULLBACK — very shallow, fast
                pa.pattern     = "PULLBACK"
                pa.valid_entry = self._pullback_valid(df, "BULL")
                pa.notes.append("Shallow pullback — tight entry off EMA8")

            elif depth_pct <= 61.8:
                # RETRACEMENT — meaningful correction, still trend-aligned
                pa.pattern     = "RETRACEMENT"
                pa.valid_entry = self._retracement_valid(df, "BULL", depth_pct)
                pa.notes.append(
                    f"Retracement to {pa.fib_level}% Fibonacci — "
                    "wait for confirmation candle")

            elif depth_pct <= 78.6:
                # DEEP RETRACEMENT — last-chance before invalidation
                pa.pattern     = "DEEP_RETRACE"
                at_key_fib     = 61.8 <= depth_pct <= 78.6
                rsi_bounce     = float(r["rsi"]) < 45 and float(r["rsi"]) > float(r1["rsi"])
                pa.valid_entry = at_key_fib and rsi_bounce
                pa.notes.append("Deep retrace — only enter on strong bounce candle")

            else:
                # REVERSAL — structure likely broken
                pa.pattern     = "REVERSAL"
                pa.direction   = "SELL"
                pa.valid_entry = (r["ema8"] < r["ema21"] and
                                  float(r["macd_hist"]) < 0)
                pa.notes.append("Trend structure broken — possible reversal")

        else:  # BEAR
            retrace    = close - slo
            depth_pct  = retrace / leg * 100
            pa.direction    = "SELL"
            pa.entry_price  = close
            pa.depth_pct    = round(depth_pct, 1)
            pa.fib_level    = _fib_label(depth_pct)

            if depth_pct <= 0:
                pa.pattern     = "CONTINUATION"
                pa.valid_entry = (adx_ok(r) and
                                  float(r["macd_hist"]) < 0 and
                                  float(r["rsi"]) > 28)

            elif depth_pct <= 23.6:
                pa.pattern     = "PULLBACK"
                pa.valid_entry = self._pullback_valid(df, "BEAR")
                pa.notes.append("Shallow pullback — tight entry off EMA8")

            elif depth_pct <= 61.8:
                pa.pattern     = "RETRACEMENT"
                pa.valid_entry = self._retracement_valid(df, "BEAR", depth_pct)
                pa.notes.append(
                    f"Retracement to {pa.fib_level}% Fibonacci — "
                    "wait for rejection candle")

            elif depth_pct <= 78.6:
                pa.pattern     = "DEEP_RETRACE"
                at_key_fib     = 61.8 <= depth_pct <= 78.6
                rsi_bounce     = float(r["rsi"]) > 55 and float(r["rsi"]) < float(r1["rsi"])
                pa.valid_entry = at_key_fib and rsi_bounce
                pa.notes.append("Deep retrace — only enter on strong rejection")

            else:
                pa.pattern     = "REVERSAL"
                pa.direction   = "BUY"
                pa.valid_entry = (r["ema8"] > r["ema21"] and
                                  float(r["macd_hist"]) > 0)
                pa.notes.append("Trend structure broken — possible reversal")

        log.debug(f"PA={pa.pattern} depth={pa.depth_pct}% fib={pa.fib_level} "
                  f"valid={pa.valid_entry} dir={pa.direction}")
        return pa

    # ── Swing-to-swing H1 detection ───────────────────────────────

    def find_swing_levels(self, df: pd.DataFrame,
                           lookback: int = 50) -> list[SwingLevel]:
        """Return confirmed swing highs and lows from recent bars."""
        levels = []
        w = df.iloc[-lookback:] if len(df) >= lookback else df
        for i in range(2, len(w) - 2):
            hi = w["High"].iloc[i]
            lo = w["Low"].iloc[i]
            # Swing high: higher than 2 bars each side
            if (hi > w["High"].iloc[i-1] and hi > w["High"].iloc[i-2] and
                    hi > w["High"].iloc[i+1] and hi > w["High"].iloc[i+2]):
                levels.append(SwingLevel(
                    price=hi, kind="HI", bar_index=i, confirmed=True))
            # Swing low: lower than 2 bars each side
            if (lo < w["Low"].iloc[i-1] and lo < w["Low"].iloc[i-2] and
                    lo < w["Low"].iloc[i+1] and lo < w["Low"].iloc[i+2]):
                levels.append(SwingLevel(
                    price=lo, kind="LO", bar_index=i, confirmed=True))
        return levels

    def nearest_swing_entry(self, df: pd.DataFrame,
                             direction: str) -> Optional[float]:
        """
        For swing trading: find the nearest swing level the price is
        pulling back to, which acts as the sniper entry zone.
        """
        levels = self.find_swing_levels(df)
        close  = float(df["Close"].iloc[-1])

        if direction == "BUY":
            # Find the most recent swing low above a key support
            lows = [l for l in levels if l.kind == "LO" and l.price < close]
            if lows:
                return max(lows, key=lambda x: x.price).price
        else:
            highs = [l for l in levels if l.kind == "HI" and l.price > close]
            if highs:
                return min(highs, key=lambda x: x.price).price
        return None

    # ── Exhaustion detection ──────────────────────────────────────

    def _detect_phase(self, df: pd.DataFrame,
                       direction: str) -> Tuple[str, bool]:
        r    = df.iloc[-1]
        ex   = 0
        phase = "CORRECTIVE"

        # Is price currently impulsing?
        if direction == "BULL":
            if (float(df["Close"].iloc[-1]) > float(df["Close"].iloc[-5]) and
                    float(r["macd_hist"]) > 0 and r["ema8"] > r["ema21"]):
                phase = "IMPULSE"
        elif direction == "BEAR":
            if (float(df["Close"].iloc[-1]) < float(df["Close"].iloc[-5]) and
                    float(r["macd_hist"]) < 0 and r["ema8"] < r["ema21"]):
                phase = "IMPULSE"

        # ── 5 exhaustion signals ──────────────────────────────
        # 1. RSI bearish/bullish divergence
        c10 = float(df["Close"].iloc[-10])
        r10 = float(df["rsi"].iloc[-10])
        if direction == "BULL":
            if float(df["Close"].iloc[-1]) > c10 and float(r["rsi"]) < r10:
                ex += 1  # price up, RSI down = bearish divergence
        else:
            if float(df["Close"].iloc[-1]) < c10 and float(r["rsi"]) > r10:
                ex += 1  # price down, RSI up = bullish divergence

        # 2. RSI extreme
        if direction == "BULL" and float(r["rsi"]) > 76: ex += 1
        if direction == "BEAR" and float(r["rsi"]) < 24: ex += 1

        # 3. Price beyond Bollinger Band
        if direction == "BULL" and float(r["Close"]) > float(r["bb_up"]):  ex += 1
        if direction == "BEAR" and float(r["Close"]) < float(r["bb_lo"]):  ex += 1

        # 4. MACD histogram shrinking (momentum fading)
        hist = df["macd_hist"].iloc[-4:].values
        if len(hist) == 4:
            if direction == "BULL" and all(hist[i] < hist[i-1] for i in range(1,4)):
                ex += 1
            if direction == "BEAR" and all(hist[i] > hist[i-1] for i in range(1,4)):
                ex += 1

        # 5. Volume declining while price extending
        vol3  = df["Volume"].iloc[-3:].mean()
        vol6  = df["Volume"].iloc[-6:-3].mean()
        if vol6 > 0 and vol3 < vol6 * 0.7:
            ex += 1

        if ex >= 3:
            phase = "EXHAUSTED"
        return phase, ex >= 3

    # ── Break of Structure ────────────────────────────────────────

    def _detect_structure_breaks(self, df: pd.DataFrame,
                                  direction: str) -> Tuple[bool, bool]:
        """
        BOS  (Break of Structure): price breaks the most recent
             swing high (bull) or low (bear) — trend continuation.
        CHoCH (Change of Character): price breaks the OPPOSITE swing —
             potential reversal.
        """
        bos = choch = False
        if len(df) < 20:
            return bos, choch
        recent = df.iloc[-20:]
        close  = float(df["Close"].iloc[-1])
        prev_hi = float(recent["High"].iloc[:-1].max())
        prev_lo = float(recent["Low"].iloc[:-1].min())

        if direction == "BULL":
            bos   = close > prev_hi
            choch = close < prev_lo
        elif direction == "BEAR":
            bos   = close < prev_lo
            choch = close > prev_hi

        return bos, choch

    # ── Helpers ───────────────────────────────────────────────────

    def _find_swing_points(self, df: pd.DataFrame,
                            lookback: int = 50) -> Tuple[Optional[float], Optional[float]]:
        w = df.iloc[-lookback:] if len(df) >= lookback else df
        return float(w["High"].max()), float(w["Low"].min())

    def _pullback_valid(self, df: pd.DataFrame, direction: str) -> bool:
        """
        Pullback = shallow and fast.
        Requires: price just touched EMA8 or EMA21, bouncing candle
        forms immediately, RSI not in extreme zone.
        """
        r  = df.iloc[-1]
        r1 = df.iloc[-2]
        if direction == "BULL":
            ema_touch  = (float(r1["Low"]) <= float(r1["ema21"]) * 1.002 or
                          float(r1["Low"]) <= float(r1["ema8"])  * 1.002)
            bull_candle = int(r["bull"]) == 1
            body_strong = float(r["body_pct"]) > 0.4
            rsi_ok      = 30 < float(r["rsi"]) < 62
            return bool(ema_touch and bull_candle and body_strong and rsi_ok)
        else:
            ema_touch  = (float(r1["High"]) >= float(r1["ema21"]) * 0.998 or
                          float(r1["High"]) >= float(r1["ema8"])  * 0.998)
            bear_candle = int(r["bull"]) == 0
            body_strong = float(r["body_pct"]) > 0.4
            rsi_ok      = 38 < float(r["rsi"]) < 70
            return bool(ema_touch and bear_candle and body_strong and rsi_ok)

    def _retracement_valid(self, df: pd.DataFrame,
                            direction: str, depth: float) -> bool:
        """
        Retracement = deeper, multi-candle correction.
        Requires: at a Fib zone (38.2–61.8), MACD turning back,
        RSI bouncing, confirmation candle.
        """
        r  = df.iloc[-1]
        r1 = df.iloc[-2]
        at_fib = 36.0 <= depth <= 65.0

        if direction == "BULL":
            macd_turn  = float(r["macd_hist"]) > float(r1["macd_hist"])
            rsi_rising = float(r["rsi"]) > float(r1["rsi"]) and float(r["rsi"]) < 60
            candle_ok  = int(r["bull"]) == 1 and float(r["body_pct"]) > 0.35
            above_50   = float(r["Close"]) > float(r["ema50"])
            return bool(at_fib and macd_turn and rsi_rising and candle_ok and above_50)
        else:
            macd_turn  = float(r["macd_hist"]) < float(r1["macd_hist"])
            rsi_falling= float(r["rsi"]) < float(r1["rsi"]) and float(r["rsi"]) > 40
            candle_ok  = int(r["bull"]) == 0 and float(r["body_pct"]) > 0.35
            below_50   = float(r["Close"]) < float(r["ema50"])
            return bool(at_fib and macd_turn and rsi_falling and candle_ok and below_50)


# ── Module-level helpers ─────────────────────────────────────────

def adx_ok(r, threshold: float = 20.0) -> bool:
    return float(r.get("adx", 0)) >= threshold

def _fib_label(d: float) -> str:
    if d <= 0:    return "Extension"
    if d <= 23.6: return "23.6"
    if d <= 38.2: return "38.2"
    if d <= 50.0: return "50.0"
    if d <= 61.8: return "61.8"
    if d <= 78.6: return "78.6"
    return "100+"
