# ═══════════════════════════════════════════════════════════════════
#  core/pattern_detector.py  —  Candlestick Pattern Detector
#
#  Detects actionable single & multi-bar patterns used by the
#  signal engine to confirm sniper entries:
#    Single bar : Pin Bar, Marubozu, Doji, Hammer, Shooting Star
#    Two bar    : Bullish/Bearish Engulfing, Tweezer Top/Bottom
#    Three bar  : Morning Star, Evening Star, Three White Soldiers,
#                 Three Black Crows, Inside Bar
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import pandas as pd
import numpy as np


@dataclass
class PatternResult:
    name:      str
    direction: str        # BUY / SELL / NEUTRAL
    strength:  int        # 1=weak  2=moderate  3=strong
    bar:       int        # index of the trigger bar (-1 = last)


class PatternDetector:

    def detect_all(self, df: pd.DataFrame,
                   lookback: int = 3) -> List[PatternResult]:
        """Run all detectors on the last `lookback` bars."""
        results = []
        if len(df) < 2:
            return results

        results += self._single_bar(df)
        results += self._two_bar(df)
        results += self._three_bar(df)
        return results

    def bullish_patterns(self, df: pd.DataFrame) -> List[PatternResult]:
        return [p for p in self.detect_all(df) if p.direction == "BUY"]

    def bearish_patterns(self, df: pd.DataFrame) -> List[PatternResult]:
        return [p for p in self.detect_all(df) if p.direction == "SELL"]

    def strongest_bullish(self, df: pd.DataFrame) -> int:
        """Return max strength of bullish patterns (0 if none)."""
        pats = self.bullish_patterns(df)
        return max((p.strength for p in pats), default=0)

    def strongest_bearish(self, df: pd.DataFrame) -> int:
        pats = self.bearish_patterns(df)
        return max((p.strength for p in pats), default=0)

    # ── Single-bar patterns ───────────────────────────────────────

    def _single_bar(self, df: pd.DataFrame) -> List[PatternResult]:
        results = []
        r = df.iloc[-1]
        o, h, l, c = float(r.Open), float(r.High), float(r.Low), float(r.Close)
        body       = abs(c - o)
        full_range = h - l
        if full_range == 0:
            return results
        upper_wick = h - max(c, o)
        lower_wick = min(c, o) - l
        body_ratio = body / full_range

        # ── Doji (indecision) ────────────────────────────────────
        if body_ratio < 0.1:
            results.append(PatternResult("Doji", "NEUTRAL", 1, -1))

        # ── Hammer (bullish reversal at bottom) ──────────────────
        if (lower_wick >= 2 * body and
                upper_wick <= 0.3 * body and
                body > 0):
            results.append(PatternResult("Hammer", "BUY", 2, -1))

        # ── Shooting Star (bearish reversal at top) ───────────────
        if (upper_wick >= 2 * body and
                lower_wick <= 0.3 * body and
                body > 0):
            results.append(PatternResult("ShootingStar", "SELL", 2, -1))

        # ── Pin Bar (strong rejection — wick > 2.5× body) ────────
        if lower_wick >= 2.5 * body and body > 0:
            results.append(PatternResult("PinBarBull", "BUY", 3, -1))
        if upper_wick >= 2.5 * body and body > 0:
            results.append(PatternResult("PinBarBear", "SELL", 3, -1))

        # ── Marubozu (full-body candle, no wicks) ─────────────────
        if body_ratio >= 0.9:
            direction = "BUY" if c > o else "SELL"
            results.append(PatternResult("Marubozu", direction, 2, -1))

        return results

    # ── Two-bar patterns ──────────────────────────────────────────

    def _two_bar(self, df: pd.DataFrame) -> List[PatternResult]:
        results = []
        if len(df) < 2:
            return results
        r0 = df.iloc[-2]   # previous bar
        r1 = df.iloc[-1]   # current bar

        o0, h0, l0, c0 = float(r0.Open), float(r0.High), float(r0.Low), float(r0.Close)
        o1, h1, l1, c1 = float(r1.Open), float(r1.High), float(r1.Low), float(r1.Close)

        # ── Bullish Engulfing ─────────────────────────────────────
        if (c0 < o0 and           # previous bearish
                c1 > o1 and       # current bullish
                o1 <= c0 and      # opens at or below prev close
                c1 >= o0):        # closes at or above prev open
            results.append(PatternResult("BullEngulfing", "BUY", 3, -1))

        # ── Bearish Engulfing ─────────────────────────────────────
        if (c0 > o0 and
                c1 < o1 and
                o1 >= c0 and
                c1 <= o0):
            results.append(PatternResult("BearEngulfing", "SELL", 3, -1))

        # ── Tweezer Bottom (two lows at same level) ───────────────
        if (abs(l0 - l1) / max(h0 - l0, 1e-9) < 0.05 and
                c0 < o0 and c1 > o1):
            results.append(PatternResult("TweezBot", "BUY", 2, -1))

        # ── Tweezer Top ───────────────────────────────────────────
        if (abs(h0 - h1) / max(h0 - l0, 1e-9) < 0.05 and
                c0 > o0 and c1 < o1):
            results.append(PatternResult("TweezTop", "SELL", 2, -1))

        # ── Inside Bar (consolidation before breakout) ────────────
        if h1 < h0 and l1 > l0:
            direction = "BUY" if c1 > (h0 + l0) / 2 else "SELL"
            results.append(PatternResult("InsideBar", direction, 1, -1))

        return results

    # ── Three-bar patterns ────────────────────────────────────────

    def _three_bar(self, df: pd.DataFrame) -> List[PatternResult]:
        results = []
        if len(df) < 3:
            return results
        r0 = df.iloc[-3]
        r1 = df.iloc[-2]
        r2 = df.iloc[-1]

        o0,_,_,c0 = float(r0.Open),float(r0.High),float(r0.Low),float(r0.Close)
        o1,_,_,c1 = float(r1.Open),float(r1.High),float(r1.Low),float(r1.Close)
        o2,_,_,c2 = float(r2.Open),float(r2.High),float(r2.Low),float(r2.Close)

        # ── Morning Star (bullish reversal) ───────────────────────
        if (c0 < o0 and                        # bar1 bearish
                abs(c1 - o1) < abs(c0 - o0) * 0.4 and  # bar2 small
                c2 > o2 and                    # bar3 bullish
                c2 > (o0 + c0) / 2):           # bar3 closes above midpoint
            results.append(PatternResult("MorningStar", "BUY", 3, -1))

        # ── Evening Star (bearish reversal) ───────────────────────
        if (c0 > o0 and
                abs(c1 - o1) < abs(c0 - o0) * 0.4 and
                c2 < o2 and
                c2 < (o0 + c0) / 2):
            results.append(PatternResult("EveningStar", "SELL", 3, -1))

        # ── Three White Soldiers (strong bull continuation) ───────
        if (c0 > o0 and c1 > o1 and c2 > o2 and
                c1 > c0 and c2 > c1 and
                o1 > o0 and o2 > o1):
            results.append(PatternResult("3WhiteSoldiers", "BUY", 3, -1))

        # ── Three Black Crows (strong bear continuation) ──────────
        if (c0 < o0 and c1 < o1 and c2 < o2 and
                c1 < c0 and c2 < c1 and
                o1 < o0 and o2 < o1):
            results.append(PatternResult("3BlackCrows", "SELL", 3, -1))

        return results
