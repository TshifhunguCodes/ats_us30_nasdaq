# ═══════════════════════════════════════════════════════════════════
#  core/executor.py  —  Converts a Signal into a live order
#  Alert is fired BEFORE the order so the trader sees it instantly.
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from typing import Optional

from core.signal_engine import Signal
from utils.logger import get_logger
from utils import signal_alert, trade_opened

log = get_logger("Executor")


class Executor:

    def __init__(self, connector, risk_manager):
        self.conn = connector
        self.risk = risk_manager

    def execute(self, sig: Signal) -> Optional[int]:
        """
        1. Validate signal
        2. Compute SL/TP
        3. Send Telegram alert IMMEDIATELY
        4. Place order
        5. Return ticket or None
        """
        if sig.direction == "NONE" or sig.score == 0:
            return None

        if not self.risk.can_trade(sig.symbol):
            return None

        # ── SL / TP ───────────────────────────────────────────────
        sl, tp = self.risk.sl_tp(
            sig.symbol, sig.direction, sig.price, sig.atr, sig.mode)

        sl_distance = abs(sig.price - sl)
        if sl_distance <= 0:
            log.error(f"SL distance zero for {sig.symbol}")
            return None

        # ── Lot size ──────────────────────────────────────────────
        lot = self.risk.lot_size(sig.symbol, sl_distance)
        if lot <= 0:
            log.error(f"Lot size zero for {sig.symbol}")
            return None

        # ── Instant Telegram signal alert (fires in background) ───
        signal_alert(
            symbol    = sig.symbol,
            direction = sig.direction,
            mode      = sig.mode,
            price     = sig.price,
            sl        = sl,
            tp        = tp,
            score     = sig.score,
            pattern   = sig.pattern,
            reason    = sig.reason,
        )

        # ── Place order ───────────────────────────────────────────
        comment = f"ATS_{sig.mode[:2]}_{sig.pattern[:4]}"
        ticket  = self.conn.market_order(
            symbol    = sig.symbol,
            direction = sig.direction,
            lot       = lot,
            sl        = sl,
            tp        = tp,
            comment   = comment,
        )

        if ticket:
            sig.sl = sl
            sig.tp = tp
            trade_opened(sig.symbol, sig.direction, sig.mode,
                         sig.price, sl, tp, lot)
            log.info(f"✓ TRADE OPEN | {sig.symbol} {sig.direction} "
                     f"[{sig.mode}] lot={lot} sl={sl:.2f} tp={tp:.2f} "
                     f"ticket={ticket}")
            return ticket

        log.error(f"Order failed for {sig.symbol} {sig.direction}")
        return None
