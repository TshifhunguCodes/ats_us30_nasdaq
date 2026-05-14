# ═══════════════════════════════════════════════════════════════════
#  data/trade_journal.py  —  Trade recording + ML feedback loop
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
import os, csv
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from utils.logger import get_logger
from utils import trade_closed as notify_closed

log = get_logger("Journal")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
JOURNAL  = os.path.join(DATA_DIR, "trades.csv")

FIELDS = ["date","symbol","mode","direction","pattern","lot",
          "entry","sl","tp","close_price","pnl_usd","rr_achieved",
          "duration_min","score","reason","exit_type"]


class TradeJournal:

    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self._open: Dict[int, dict] = {}
        self._strategies: Dict[str, object] = {}   # symbol → strategy (for ML feedback)
        if not os.path.exists(JOURNAL):
            with open(JOURNAL, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def register_strategy(self, symbol: str, strategy):
        """Register a strategy so the journal can call on_trade_closed."""
        self._strategies[symbol] = strategy

    # ── Open / close ──────────────────────────────────────────────

    def record_open(self, ticket: int, symbol: str, mode: str,
                    direction: str, pattern: str, lot: float,
                    entry: float, sl: float, tp: float,
                    score: int, reason: str):
        self._open[ticket] = {
            "date":       datetime.utcnow().isoformat(),
            "symbol":     symbol,
            "mode":       mode,
            "direction":  direction,
            "pattern":    pattern,
            "lot":        lot,
            "entry":      entry,
            "sl":         sl,
            "tp":         tp,
            "score":      score,
            "reason":     reason,
            "_opened_at": datetime.utcnow(),
        }
        log.info(f"Journal OPEN ticket={ticket} {symbol} {direction} [{mode}] "
                 f"entry={entry:.2f}")

    def record_close(self, ticket: int, close_price: float,
                     pnl_usd: float, exit_type: str = "TP"):
        trade = self._open.pop(ticket, None)
        if trade is None:
            log.warning(f"Close for unknown ticket {ticket}")
            return

        duration = int((datetime.utcnow() - trade["_opened_at"]).total_seconds() / 60)
        entry    = trade["entry"]
        sl       = trade["sl"]
        tp       = trade["tp"]
        rr_plan  = abs(tp - entry) / max(abs(entry - sl), 1e-9)
        rr_achieved = abs(close_price - entry) / max(abs(entry - sl), 1e-9)
        if pnl_usd < 0:
            rr_achieved = -rr_achieved

        row = {
            "date":          trade["date"],
            "symbol":        trade["symbol"],
            "mode":          trade["mode"],
            "direction":     trade["direction"],
            "pattern":       trade["pattern"],
            "lot":           trade["lot"],
            "entry":         round(entry, 2),
            "sl":            round(sl, 2),
            "tp":            round(tp, 2),
            "close_price":   round(close_price, 2),
            "pnl_usd":       round(pnl_usd, 2),
            "rr_achieved":   round(rr_achieved, 2),
            "duration_min":  duration,
            "score":         trade["score"],
            "reason":        trade["reason"],
            "exit_type":     exit_type,
        }
        with open(JOURNAL, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)

        # Notify
        notify_closed(trade["symbol"], pnl_usd,
                      f"[{trade['mode']}] {trade['pattern']} {exit_type}")

        # ML feedback
        strat = self._strategies.get(trade["symbol"])
        if strat and hasattr(strat, "on_trade_closed"):
            strat.on_trade_closed(pnl_usd)

        log.info(f"Journal CLOSE ticket={ticket} pnl={pnl_usd:+.2f} "
                 f"exit={exit_type} dur={duration}min")

    # ── Monitor open positions for closes ─────────────────────────

    def sync_closed_positions(self, connector):
        """
        Compare our open dict against MT5.
        Any ticket no longer open in MT5 has been closed (SL/TP/manual).
        """
        if not self._open:
            return
        for ticket in list(self._open.keys()):
            positions = connector.get_open_positions()
            tickets   = [p.ticket for p in positions]
            if ticket not in tickets:
                # Fetch from MT5 history
                pnl, close_price, exit_type = self._fetch_close_from_history(
                    connector, ticket)
                self.record_close(ticket, close_price, pnl, exit_type)

    @staticmethod
    def _fetch_close_from_history(connector, ticket: int):
        """Get close details from MT5 deal history."""
        try:
            import MetaTrader5 as mt5
            from datetime import timedelta
            deals = mt5.history_deals_get(
                datetime.utcnow() - timedelta(days=1),
                datetime.utcnow()
            )
            if deals:
                for d in reversed(deals):
                    if d.position_id == ticket and d.entry == mt5.DEAL_ENTRY_OUT:
                        exit_type = "TP" if d.profit > 0 else "SL"
                        return d.profit, d.price, exit_type
        except Exception:
            pass
        return 0.0, 0.0, "UNKNOWN"

    # ── Statistics ────────────────────────────────────────────────

    def summary(self) -> dict:
        if not os.path.exists(JOURNAL):
            return {}
        df = pd.read_csv(JOURNAL)
        if df.empty:
            return {"trades": 0}
        wins  = df[df["pnl_usd"] > 0]
        total = len(df)
        by_mode = df.groupby("mode")["pnl_usd"].sum().to_dict()
        by_pat  = df.groupby("pattern")["pnl_usd"].mean().round(2).to_dict()
        return {
            "total_trades": total,
            "win_rate_%":   round(len(wins)/total*100, 1),
            "net_pnl":      round(df["pnl_usd"].sum(), 2),
            "avg_pnl":      round(df["pnl_usd"].mean(), 2),
            "best_trade":   round(df["pnl_usd"].max(), 2),
            "worst_trade":  round(df["pnl_usd"].min(), 2),
            "avg_rr":       round(df["rr_achieved"].mean(), 2),
            "by_mode":      by_mode,
            "by_pattern":   by_pat,
        }

    def print_summary(self):
        s = self.summary()
        if not s:
            log.info("No trades recorded yet.")
            return
        log.info("=== PERFORMANCE SUMMARY ====================")
        for k, v in s.items():
            log.info(f"  {k:<18}: {v}")
        log.info("============================================")
