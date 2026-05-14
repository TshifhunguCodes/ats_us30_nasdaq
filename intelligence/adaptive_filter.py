# ═══════════════════════════════════════════════════════════════════
#  intelligence/adaptive_filter.py
#
#  Combines THREE intelligence layers:
#    1. UnsupervisedModel  — K-Means regime detection + anomaly filter
#    2. RLAgent            — Q-learning, learns from real P&L outcomes
#
#  A signal from the rule-based engine passes ONLY when:
#    • No anomaly detected on current bar
#    • Unsupervised regime agrees with trade direction
#      (BULL regime → only BUY passes; BEAR → only SELL)
#    • RL agent does not veto (it learns over time what works)
#
#  The system literally watches the charts, groups market conditions
#  into regimes on its own, and learns from every trade result.
#  Zero labels. Zero human input after initial fit.
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
import pandas as pd
from intelligence.unsupervised_model import UnsupervisedModel
from intelligence.rl_agent import RLAgent
from utils.logger import get_logger
from utils import ml_update

log = get_logger("AdaptiveFilter")


class AdaptiveFilter:

    def __init__(self, symbol: str):
        self.symbol  = symbol
        self.unsup   = UnsupervisedModel(symbol)   # unsupervised regime model
        self.rl      = RLAgent(symbol)             # reinforcement learning agent
        self._trades_since_fit = 0
        self._history_df = None

    # ── Main gate ─────────────────────────────────────────────────

    def approve(self, direction: str, df: pd.DataFrame,
                mode: str = "SCALP") -> tuple[bool, str]:
        """
        Returns (approved: bool, reason: str).
        All three checks must pass for signal to be approved.
        """
        reasons = []

        # ── 1. Anomaly check ──────────────────────────────────────
        if self.unsup.is_anomaly(df):
            return False, "ANOMALY detected — skip"

        # ── 2. Regime check (unsupervised) ────────────────────────
        regime, conf = self.unsup.predict_regime(df)
        regime_dir   = self.unsup.direction_from_regime(regime)
        reasons.append(f"Regime={regime}({conf:.0%})")

        if self.unsup._trained:
            # Hard veto: regime strongly opposes direction
            regime_veto = (
                regime_dir != "NONE" and
                regime_dir != direction and
                conf > 0.55
            )
            if regime_veto:
                return False, f"Regime VETO: {regime} vs {direction} | " + " | ".join(reasons)
        else:
            reasons.append("Regime_untrained=pass")

        # ── 3. RL agent check ─────────────────────────────────────
        rl_dir, rl_conf = self.rl.decide(df)
        reasons.append(f"RL={rl_dir}({rl_conf:.0%})")

        rl_veto = (
            rl_dir != "HOLD" and
            rl_dir != direction and
            rl_conf > 0.60
        )
        if rl_veto:
            return False, "RL VETO: " + " | ".join(reasons)

        return True, " | ".join(reasons)

    # ── Feedback loop ─────────────────────────────────────────────

    def on_trade_closed(self, pnl: float, df: pd.DataFrame,
                        was_trending: bool = True):
        """
        Called whenever a trade closes.
        - RL agent receives reward from actual P&L
        - Unsupervised model accumulates data and self-updates
        """
        # RL: learn from the outcome
        self.rl.reward(pnl, was_trending=was_trending)

        # Accumulate bars for unsupervised re-fit
        self._history_df = (
            pd.concat([self._history_df, df]).drop_duplicates()
            if self._history_df is not None else df.copy()
        )
        self._trades_since_fit += 1

        # Trigger unsupervised re-fit every 30 closed trades
        if self._trades_since_fit >= 30 and len(self._history_df) >= 200:
            log.info(f"[{self.symbol}] Auto re-clustering on {len(self._history_df)} bars…")
            self.unsup.fit(self._history_df)
            self._trades_since_fit = 0
            rl_s = self.rl.stats()
            log.info(f"[{self.symbol}] Unsupervised update done | "
                     f"RL eps={rl_s['episodes']} ε={rl_s['epsilon']:.4f}")
            ml_update(self.symbol,
                      conf * 100 if (regime, conf := self.unsup.predict_regime(df)) else 0,
                      rl_s["episodes"])

        # Also let unsupervised model self-update on raw bar count
        self.unsup.update(df)

    def initial_fit(self, df: pd.DataFrame) -> bool:
        """
        First-time unsupervised fit on historical data.
        Called once at startup with as many bars as available.
        No labels needed — pure self-organisation.
        """
        log.info(f"[{self.symbol}] Initial unsupervised fit on {len(df)} bars…")
        ok = self.unsup.fit(df)
        if ok:
            regime_map = self.unsup._regime_map
            log.info(f"[{self.symbol}] Discovered regimes: {regime_map}")
        return ok

    def stats(self) -> dict:
        return {
            "symbol":      self.symbol,
            "unsup_stats": self.unsup.stats(),
            "rl_stats":    self.rl.stats(),
        }
