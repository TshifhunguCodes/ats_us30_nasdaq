# ═══════════════════════════════════════════════════════════════════
#  data/performance_tracker.py  —  Deep performance analytics
#  Reads from trade_journal CSV and produces full stats.
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
import os
from typing import Dict
import pandas as pd
import numpy as np
from utils.logger import get_logger

log = get_logger("PerfTracker")

JOURNAL = os.path.join(os.path.dirname(__file__), "..", "logs", "trades.csv")


class PerformanceTracker:

    def __init__(self):
        self._df: pd.DataFrame = self._load()

    def reload(self):
        self._df = self._load()

    # ── Core stats ────────────────────────────────────────────────

    def full_stats(self) -> Dict:
        self.reload()
        df = self._df
        if df.empty:
            return {"status": "No trades yet"}

        wins   = df[df["pnl_usd"] > 0]
        losses = df[df["pnl_usd"] < 0]
        total  = len(df)

        stats = {
            # Volume
            "total_trades":    total,
            "wins":            len(wins),
            "losses":          len(losses),
            "win_rate_%":      round(len(wins) / total * 100, 1),

            # P&L
            "net_pnl":         round(df["pnl_usd"].sum(), 2),
            "avg_pnl":         round(df["pnl_usd"].mean(), 2),
            "avg_win":         round(wins["pnl_usd"].mean(), 2) if len(wins) else 0,
            "avg_loss":        round(losses["pnl_usd"].mean(), 2) if len(losses) else 0,
            "largest_win":     round(df["pnl_usd"].max(), 2),
            "largest_loss":    round(df["pnl_usd"].min(), 2),

            # Risk-reward
            "avg_rr":          round(df["rr_achieved"].mean(), 2),
            "profit_factor":   self._profit_factor(df),

            # Drawdown
            "max_drawdown_%":  round(self._max_dd(df), 2),

            # Streaks
            "best_streak":     self._streak(df, "win"),
            "worst_streak":    self._streak(df, "loss"),

            # By mode
            "scalp_pnl":       round(df[df["mode"]=="SCALP"]["pnl_usd"].sum(), 2) if "mode" in df else 0,
            "swing_pnl":       round(df[df["mode"]=="SWING"]["pnl_usd"].sum(), 2) if "mode" in df else 0,

            # By symbol
            "us30_pnl":        round(df[df["symbol"].str.contains("US30", na=False)]["pnl_usd"].sum(), 2),
            "nas_pnl":         round(df[df["symbol"].str.contains("NAS|US100", na=False)]["pnl_usd"].sum(), 2),

            # By pattern
            "best_pattern":    self._best_pattern(df),
            "worst_pattern":   self._worst_pattern(df),

            # Timing
            "avg_duration_min": round(df["duration_min"].mean(), 1) if "duration_min" in df else 0,
        }
        return stats

    def print_stats(self):
        stats = self.full_stats()
        log.info("=" * 50)
        log.info("  PERFORMANCE REPORT")
        log.info("=" * 50)
        for k, v in stats.items():
            log.info(f"  {k:<22}: {v}")
        log.info("=" * 50)

    def pattern_breakdown(self) -> pd.DataFrame:
        """Return per-pattern win rate and avg P&L."""
        self.reload()
        if self._df.empty or "pattern" not in self._df.columns:
            return pd.DataFrame()
        g = self._df.groupby("pattern")["pnl_usd"]
        return pd.DataFrame({
            "count":    g.count(),
            "win_rate": (self._df[self._df["pnl_usd"] > 0]
                         .groupby("pattern")["pnl_usd"].count() /
                         g.count() * 100).round(1),
            "avg_pnl":  g.mean().round(2),
            "total_pnl": g.sum().round(2),
        }).sort_values("avg_pnl", ascending=False)

    def equity_curve(self) -> pd.Series:
        """Cumulative P&L series for charting."""
        self.reload()
        if self._df.empty:
            return pd.Series(dtype=float)
        return self._df["pnl_usd"].cumsum()

    # ── Helpers ───────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        if not os.path.exists(JOURNAL):
            return pd.DataFrame()
        try:
            return pd.read_csv(JOURNAL)
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def _profit_factor(df: pd.DataFrame) -> float:
        gw = df[df["pnl_usd"] > 0]["pnl_usd"].sum()
        gl = abs(df[df["pnl_usd"] < 0]["pnl_usd"].sum())
        return round(gw / gl, 2) if gl > 0 else float("inf")

    @staticmethod
    def _max_dd(df: pd.DataFrame) -> float:
        cumulative = df["pnl_usd"].cumsum()
        roll_max   = cumulative.cummax()
        dd         = roll_max - cumulative
        return float(dd.max())

    @staticmethod
    def _streak(df: pd.DataFrame, kind: str) -> int:
        flag   = (df["pnl_usd"] > 0) if kind == "win" else (df["pnl_usd"] < 0)
        streak = max_streak = 0
        for v in flag:
            if v:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        return max_streak

    @staticmethod
    def _best_pattern(df: pd.DataFrame) -> str:
        if "pattern" not in df.columns or df.empty:
            return "N/A"
        return df.groupby("pattern")["pnl_usd"].mean().idxmax()

    @staticmethod
    def _worst_pattern(df: pd.DataFrame) -> str:
        if "pattern" not in df.columns or df.empty:
            return "N/A"
        return df.groupby("pattern")["pnl_usd"].mean().idxmin()
