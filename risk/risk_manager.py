# ═══════════════════════════════════════════════════════════════════
#  risk/risk_manager.py  —  Full risk management engine
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from datetime import date
from typing import Tuple, Optional
import math

from config.settings import (RISK_PER_TRADE_PCT, MAX_DAILY_LOSS_PCT,
                              MAX_OPEN_TRADES, MAX_TRADES_PER_SYMBOL,
                              SCALP_SL_ATR, SCALP_TP_ATR,
                              SWING_SL_ATR, SWING_TP_ATR,
                              TRAILING_STOP_ENABLED, TRAILING_STOP_POINTS)
from utils.logger import get_logger
from utils.notifier import daily_halt as notify_halt

log = get_logger("RiskManager")


class RiskManager:

    def __init__(self, connector):
        self.conn         = connector
        self._start_eq    = None
        self._today       = None
        self._halted      = False

    # ── Daily loss guard ──────────────────────────────────────────

    def check_daily_limit(self) -> bool:
        if self._halted:
            return False
        today  = date.today()
        equity = self.conn.get_equity()

        # Reset at start of new day
        if self._today != today:
            self._today   = today
            self._start_eq = equity
            self._halted  = False
            log.info(f"New day — start equity: {equity:.2f}")
            return True

        if self._start_eq and self._start_eq > 0:
            drawdown = (self._start_eq - equity) / self._start_eq * 100
            if drawdown >= MAX_DAILY_LOSS_PCT:
                self._halted = True
                msg = (f"Daily loss limit hit: {drawdown:.2f}% "
                       f"(limit {MAX_DAILY_LOSS_PCT}%)")
                log.critical(msg)
                notify_halt(msg)
                return False
        return True

    def is_halted(self) -> bool:
        return self._halted

    # ── Trade gate (checks before placing any order) ──────────────

    def can_trade(self, symbol: str) -> bool:
        if self._halted:
            log.warning("HALTED — no new trades")
            return False
        if self.conn.count_all_positions() >= MAX_OPEN_TRADES:
            log.info("Max open trades reached")
            return False
        if self.conn.count_positions(symbol) >= MAX_TRADES_PER_SYMBOL:
            log.info(f"Max trades for {symbol} reached")
            return False
        return True

    # ── SL / TP calculation ───────────────────────────────────────

    def sl_tp(self, symbol: str, direction: str,
              price: float, atr: float,
              mode: str = "SCALP") -> Tuple[float, float]:
        """
        Calculate SL and TP from ATR.
        Volatile trend: widen SL slightly to avoid stop-hunts.
        Returns (sl, tp) as absolute prices.
        """
        info = self.conn.get_symbol_info(symbol)
        digits = info.digits if info else 2

        sl_mult = SCALP_SL_ATR if mode == "SCALP" else SWING_SL_ATR
        tp_mult = SCALP_TP_ATR if mode == "SCALP" else SWING_TP_ATR

        sl_dist = atr * sl_mult
        tp_dist = atr * tp_mult

        if direction == "BUY":
            sl = round(price - sl_dist, digits)
            tp = round(price + tp_dist, digits)
        else:
            sl = round(price + sl_dist, digits)
            tp = round(price - tp_dist, digits)

        log.debug(f"SL/TP [{mode}] {direction} price={price:.2f} "
                  f"SL={sl:.2f} TP={tp:.2f} ATR={atr:.2f}")
        return sl, tp

    # ── Position sizing (fixed-fractional) ───────────────────────

    def lot_size(self, symbol: str, sl_distance: float) -> float:
        """
        risk_amount = balance × RISK_PCT / 100
        lot = risk_amount / (sl_distance × tick_value_per_lot / tick_size)
        """
        if sl_distance <= 0:
            return 0.01

        balance = self.conn.get_balance()
        info    = self.conn.get_symbol_info(symbol)
        if not info:
            return 0.01

        risk_amount   = balance * RISK_PER_TRADE_PCT / 100
        tick_val      = info.trade_tick_value
        tick_size     = info.trade_tick_size

        if tick_size <= 0 or tick_val <= 0:
            return 0.01

        ticks_in_sl   = sl_distance / tick_size
        value_per_lot = ticks_in_sl * tick_val
        if value_per_lot <= 0:
            return 0.01

        raw = risk_amount / value_per_lot
        lot = self._normalise(raw, info)
        log.info(f"Lot [{symbol}]: {lot} | risk ${risk_amount:.2f} | SL dist={sl_distance:.2f}")
        return lot

    # ── Trailing stop manager ─────────────────────────────────────

    def manage_trailing_stops(self):
        if not TRAILING_STOP_ENABLED:
            return
        for pos in self.conn.get_open_positions():
            self._trail(pos)

    def _trail(self, pos):
        tick = self.conn.get_tick(pos.symbol)
        if not tick:
            return
        info  = self.conn.get_symbol_info(pos.symbol)
        point = info.point if info else 0.01
        dist  = TRAILING_STOP_POINTS * point
        digs  = info.digits if info else 2

        if pos.type == 0:   # BUY
            new_sl = round(tick["bid"] - dist, digs)
            if new_sl > (pos.sl or 0) + point:
                if self.conn.modify_sl(pos.ticket, new_sl):
                    log.debug(f"Trail BUY {pos.ticket} SL→{new_sl:.2f}")
        else:               # SELL
            new_sl = round(tick["ask"] + dist, digs)
            if pos.sl == 0 or new_sl < pos.sl - point:
                if self.conn.modify_sl(pos.ticket, new_sl):
                    log.debug(f"Trail SELL {pos.ticket} SL→{new_sl:.2f}")

    # ── Break-even mover ─────────────────────────────────────────

    def move_to_breakeven(self, pos, buffer_points: int = 10):
        """Move SL to entry + small buffer once in profit."""
        info  = self.conn.get_symbol_info(pos.symbol)
        point = info.point if info else 0.01
        digs  = info.digits if info else 2
        buf   = buffer_points * point

        if pos.type == 0:   # BUY
            be_sl = round(pos.price_open + buf, digs)
            tick  = self.conn.get_tick(pos.symbol)
            if tick and tick["bid"] > pos.price_open + buf * 3:
                if pos.sl < be_sl:
                    self.conn.modify_sl(pos.ticket, be_sl)
                    log.info(f"BE: BUY {pos.ticket} SL→{be_sl:.2f}")
        else:               # SELL
            be_sl = round(pos.price_open - buf, digs)
            tick  = self.conn.get_tick(pos.symbol)
            if tick and tick["ask"] < pos.price_open - buf * 3:
                if pos.sl == 0 or pos.sl > be_sl:
                    self.conn.modify_sl(pos.ticket, be_sl)
                    log.info(f"BE: SELL {pos.ticket} SL→{be_sl:.2f}")

    def manage_open_positions(self):
        """Called every loop: trailing stop + break-even."""
        for pos in self.conn.get_open_positions():
            self.move_to_breakeven(pos)
        self.manage_trailing_stops()

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _normalise(raw: float, info) -> float:
        mn   = info.volume_min  or 0.01
        mx   = info.volume_max  or 100.0
        step = info.volume_step or 0.01
        lot  = max(mn, min(mx, raw))
        lot  = round(round(lot / step) * step, 2)
        return lot
