# ═══════════════════════════════════════════════════════════════════
#  strategies/nasdaq_strategy.py  —  NAS100 (Nasdaq) Strategy
#
#  Nasdaq characteristics:
#    • Tech-heavy momentum index — bigger intraday swings than US30
#    • VWAP acts as magnet — trade in direction of VWAP bias
#    • Higher ADX threshold needed (more volatile)
#    • NY open breakout very reliable
#    • Deeper retracements common before continuation
#    • Scalp M5 + swing H1
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd

from core.indicators import compute_all
from core.signal_engine import SignalEngine, Signal
from core.market_structure import MarketStructure
from intelligence.adaptive_filter import AdaptiveFilter
from utils.logger import get_logger
from utils.time_utils import in_session, is_friday_close
from config.settings import SYMBOLS, TF, ADX_MIN

log = get_logger("NASDAQStrategy")
SYMBOL = SYMBOLS["NASDAQ"]
_ms    = MarketStructure()


class NasdaqStrategy:

    def __init__(self, signal_engine: SignalEngine,
                 risk_manager, connector):
        self.signals  = signal_engine
        self.risk     = risk_manager
        self.conn     = connector
        self.ml       = AdaptiveFilter(SYMBOL)

    # ── Main run ─────────────────────────────────────────────────

    def run_scalp(self) -> Optional[Signal]:
        if not self._pre_checks():
            return None

        sig = self.signals.evaluate_scalp(SYMBOL)
        if sig.direction == "NONE":
            return None

        # Nasdaq-specific: VWAP must agree
        if not self._vwap_aligned(sig.direction):
            log.debug("[NAS] Scalp blocked — VWAP misaligned")
            return None

        return self._ml_gate(sig)

    def run_swing(self) -> Optional[Signal]:
        if not self._pre_checks():
            return None

        sig = self.signals.evaluate_swing(SYMBOL)
        if sig.direction == "NONE":
            return None

        # Nasdaq swing: need stronger trend (more volatile)
        if sig.trend and float(sig.trend.adx) < ADX_MIN + 5:
            log.debug(f"[NAS] Swing skipped — ADX={sig.trend.adx:.1f} too low")
            return None

        # VWAP filter for swing too
        if not self._vwap_aligned(sig.direction):
            log.debug("[NAS] Swing blocked — VWAP misaligned")
            return None

        return self._ml_gate(sig)

    def on_trade_closed(self, pnl: float):
        df = self._latest_df(TF["scalp"])
        if df is not None:
            was_trending = self._is_trending()
            self.ml.on_trade_closed(pnl, df, was_trending)

    # ── Nasdaq-specific filters ───────────────────────────────────

    def _pre_checks(self) -> bool:
        if not in_session(SYMBOL):
            return False
        if is_friday_close():
            return False
        if not self.risk.check_daily_limit():
            return False
        return True

    def _vwap_aligned(self, direction: str) -> bool:
        """
        Rolling VWAP from today's M5 bars.
        Only trade in direction of price vs VWAP.
        """
        df = self.conn.get_ohlcv(SYMBOL, "M5", 300)
        if df is None or len(df) < 10:
            return True   # can't compute → allow
        df = df.copy()
        df["tp"]     = (df["High"] + df["Low"] + df["Close"]) / 3
        df["tp_vol"] = df["tp"] * df["Volume"]
        vwap  = df["tp_vol"].sum() / max(df["Volume"].sum(), 1e-9)
        close = float(df["Close"].iloc[-1])
        return close > vwap if direction == "BUY" else close < vwap

    def _ml_gate(self, sig: Signal) -> Optional[Signal]:
        df = self._latest_df(TF["scalp"] if sig.mode == "SCALP" else TF["swing"])
        if df is None:
            return sig

        approved, ml_reason = self.ml.approve(sig.direction, df, sig.mode)
        if not approved:
            log.info(f"[NAS] {sig.mode} blocked by ML: {ml_reason}")
            return None

        sig.reason += f" | ML:{ml_reason}"
        return sig

    def _is_trending(self) -> bool:
        df = self._latest_df(TF["trend"])
        if df is None:
            return True
        t = _ms.analyse_trend(df)
        return t.strength in ("MODERATE", "STRONG")

    def _latest_df(self, tf: str, n: int = 300) -> Optional[pd.DataFrame]:
        raw = self.conn.get_ohlcv(SYMBOL, tf, n)
        if raw is None or len(raw) < 60:
            return None
        return compute_all(raw)

    def pretrain(self, n_bars: int = 1000):
        """Pre-train ML on historical bars before live trading."""
        for tf in [TF["scalp"], TF["swing"]]:
            raw = self.conn.get_ohlcv(SYMBOL, tf, n_bars)
            if raw is not None and len(raw) >= 200:
                df = compute_all(raw)
                self.ml.initial_fit(df)
                log.info(f"[NAS] Pre-trained on {len(df)} {tf} bars")
