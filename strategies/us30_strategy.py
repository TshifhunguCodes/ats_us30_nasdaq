# ═══════════════════════════════════════════════════════════════════
#  strategies/us30_strategy.py  —  US30 (Dow Jones) Strategy
#
#  US30 characteristics:
#    • Trend-following index — strong momentum moves
#    • Sensitive to NY open (09:30 ET / 13:30 UTC)
#    • Volatile on economic news — session filter critical
#    • Pullbacks are usually shallow (blue-chip momentum)
#    • Scalp M5 around session open + swing H1 for day moves
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from typing import Optional

import pandas as pd

from core.indicators import compute_all
from core.signal_engine import SignalEngine, Signal
from core.market_structure import MarketStructure
from intelligence.adaptive_filter import AdaptiveFilter
from utils.logger import get_logger
from utils.time_utils import in_session, is_friday_close
from config.settings import SYMBOLS, TF

log = get_logger("US30Strategy")
SYMBOL = SYMBOLS["US30"]
_ms    = MarketStructure()


class US30Strategy:

    def __init__(self, signal_engine: SignalEngine,
                 risk_manager, connector):
        self.signals  = signal_engine
        self.risk     = risk_manager
        self.conn     = connector
        self.ml       = AdaptiveFilter(SYMBOL)

    # ── Main run (called every loop tick) ────────────────────────

    def run_scalp(self) -> Optional[Signal]:
        if not self._pre_checks():
            return None

        sig = self.signals.evaluate_scalp(SYMBOL)
        if sig.direction == "NONE":
            return None

        return self._ml_gate(sig)

    def run_swing(self) -> Optional[Signal]:
        if not self._pre_checks():
            return None

        sig = self.signals.evaluate_swing(SYMBOL)
        if sig.direction == "NONE":
            return None

        # Additional US30 swing filter: require moderate+ trend
        if sig.trend and sig.trend.strength == "WEAK":
            log.debug("[US30] Swing skipped — weak ADX")
            return None

        return self._ml_gate(sig)

    def on_trade_closed(self, pnl: float):
        """Feed closed trade P&L back to ML for learning."""
        df = self._latest_df(TF["scalp"])
        if df is not None:
            was_trending = self._is_trending()
            self.ml.on_trade_closed(pnl, df, was_trending)

    # ── US30-specific filters ─────────────────────────────────────

    def _pre_checks(self) -> bool:
        if not in_session(SYMBOL):
            return False
        if is_friday_close():
            return False
        if not self.risk.check_daily_limit():
            return False
        return True

    def _ml_gate(self, sig: Signal) -> Optional[Signal]:
        """Pass signal through ML adaptive filter."""
        df = self._latest_df(TF["scalp"] if sig.mode == "SCALP" else TF["swing"])
        if df is None:
            return sig   # no data — allow through

        approved, ml_reason = self.ml.approve(sig.direction, df, sig.mode)
        if not approved:
            log.info(f"[US30] {sig.mode} signal BLOCKED by ML: {ml_reason}")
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
        """Load history and train ML models before live trading."""
        for tf in [TF["scalp"], TF["swing"]]:
            raw = self.conn.get_ohlcv(SYMBOL, tf, n_bars)
            if raw is not None and len(raw) >= 200:
                df = compute_all(raw)
                self.ml.initial_fit(df)
                log.info(f"[US30] Pre-trained on {len(df)} {tf} bars")
