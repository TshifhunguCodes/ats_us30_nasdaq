# ═══════════════════════════════════════════════════════════════════
#  broker/mt5_connector.py  —  Full MT5 interface
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
from typing import Optional, List, Dict
import pandas as pd
import MetaTrader5 as mt5
from config.settings import (MT5_LOGIN, MT5_PASSWORD, MT5_SERVER,
                              MT5_PATH, MAGIC_NUMBER, SLIPPAGE)
from utils.logger import get_logger
from broker.data_extractor import resolve_symbol

log = get_logger("MT5")

_TF_MAP = {
    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}


class MT5Connector:

    def __init__(self):
        self._ok = False

    # ── Connection ────────────────────────────────────────────────
    def connect(self) -> bool:
        if not mt5.initialize(path=MT5_PATH, login=MT5_LOGIN,
                              password=MT5_PASSWORD, server=MT5_SERVER):
            log.error(f"MT5 init failed: {mt5.last_error()}")
            return False
        info = mt5.account_info()
        if not info:
            mt5.shutdown(); return False
        log.info(f"✓ MT5 Connected | #{info.login} | "
                 f"Balance: {info.balance:.2f} {info.currency} | {info.server}")
        self._ok = True
        return True

    def disconnect(self):
        mt5.shutdown(); self._ok = False
        log.info("MT5 disconnected.")

    def is_connected(self) -> bool:
        return self._ok and mt5.terminal_info() is not None

    def reconnect(self) -> bool:
        self.disconnect()
        return self.connect()

    # ── Market data ───────────────────────────────────────────────
    def get_ohlcv(self, symbol: str, tf: str, n: int = 500) -> Optional[pd.DataFrame]:
        try:
            resolved_symbol = resolve_symbol(symbol)
        except RuntimeError as e:
            log.error(f"Symbol resolution failed for {symbol}: {e}")
            return None

        tfv = _TF_MAP.get(tf.upper())
        if tfv is None:
            log.error(f"Unknown TF: {tf}"); return None
        rates = mt5.copy_rates_from_pos(resolved_symbol, tfv, 0, n)
        if rates is None or len(rates) == 0:
            log.warning(f"No data {symbol} ({resolved_symbol}) {tf}: {mt5.last_error()}"); return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
        df.rename(columns={"open":"Open","high":"High","low":"Low",
                            "close":"Close","tick_volume":"Volume"}, inplace=True)
        return df[["Open","High","Low","Close","Volume"]]

    def get_tick(self, symbol: str) -> Optional[Dict]:
        try:
            resolved_symbol = resolve_symbol(symbol)
        except RuntimeError as e:
            log.error(f"Symbol resolution failed for {symbol}: {e}")
            return None
        t = mt5.symbol_info_tick(resolved_symbol)
        return {"bid": t.bid, "ask": t.ask, "spread": t.ask - t.bid} if t else None

    def get_symbol_info(self, symbol: str):
        try:
            resolved_symbol = resolve_symbol(symbol)
        except RuntimeError as e:
            log.error(f"Symbol resolution failed for {symbol}: {e}")
            return None
        info = mt5.symbol_info(resolved_symbol)
        if info is None:
            log.error(f"Symbol info not found: {symbol} ({resolved_symbol})")
        return info

    # ── Account ───────────────────────────────────────────────────
    def get_balance(self) -> float:
        i = mt5.account_info(); return i.balance if i else 0.0

    def get_equity(self) -> float:
        i = mt5.account_info(); return i.equity if i else 0.0

    def get_open_positions(self, symbol: str = None) -> List:
        pos = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        return [p for p in (pos or []) if p.magic == MAGIC_NUMBER]

    def count_positions(self, symbol: str = None) -> int:
        return len(self.get_open_positions(symbol))

    def count_all_positions(self) -> int:
        return len(self.get_open_positions())

    # ── Orders ────────────────────────────────────────────────────
    def market_order(self, symbol: str, direction: str, lot: float,
                     sl: float, tp: float, comment: str = "ATS") -> Optional[int]:
        try:
            resolved_symbol = resolve_symbol(symbol)
        except RuntimeError as e:
            log.error(f"Symbol resolution failed for {symbol}: {e}")
            return None

        tick = self.get_tick(symbol)
        if not tick:
            log.error(f"No tick for {symbol}"); return None

        otype = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        price = tick["ask"] if direction == "BUY" else tick["bid"]

        req = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       resolved_symbol,
            "volume":       lot,
            "type":         otype,
            "price":        price,
            "sl":           sl,
            "tp":           tp,
            "slippage":     SLIPPAGE,
            "magic":        MAGIC_NUMBER,
            "comment":      comment[:31],
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(req)
        if res.retcode != mt5.TRADE_RETCODE_DONE:
            log.error(f"Order FAILED {symbol} ({resolved_symbol}) {direction}: rc={res.retcode} {res.comment}")
            return None
        log.info(f"✓ Order filled | {symbol} ({resolved_symbol}) {direction} lot={lot} "
                 f"price={price:.2f} SL={sl:.2f} TP={tp:.2f} ticket={res.order}")
        return res.order

    def close_position(self, ticket: int) -> bool:
        pos = next((p for p in (mt5.positions_get() or []) if p.ticket == ticket), None)
        if not pos: return False
        direction = "SELL" if pos.type == 0 else "BUY"
        otype = mt5.ORDER_TYPE_SELL if direction == "SELL" else mt5.ORDER_TYPE_BUY
        tick  = self.get_tick(pos.symbol)
        if not tick: return False
        price = tick["bid"] if direction == "SELL" else tick["ask"]
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol,
            "volume": pos.volume, "type": otype, "position": ticket,
            "price": price, "slippage": SLIPPAGE, "magic": MAGIC_NUMBER,
            "comment": "ATS_CLOSE", "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(req)
        ok = res.retcode == mt5.TRADE_RETCODE_DONE
        if ok: log.info(f"✓ Closed ticket={ticket}")
        else:  log.error(f"Close failed ticket={ticket} rc={res.retcode}")
        return ok

    def close_all(self, symbol: str = None):
        for p in self.get_open_positions(symbol):
            self.close_position(p.ticket)

    def modify_sl(self, ticket: int, sl: float) -> bool:
        res = mt5.order_send({"action": mt5.TRADE_ACTION_SLTP,
                               "position": ticket, "sl": sl})
        return res.retcode == mt5.TRADE_RETCODE_DONE

    def modify_tp(self, ticket: int, tp: float) -> bool:
        res = mt5.order_send({"action": mt5.TRADE_ACTION_SLTP,
                               "position": ticket, "tp": tp})
        return res.retcode == mt5.TRADE_RETCODE_DONE
