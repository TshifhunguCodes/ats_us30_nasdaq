"""
Demo trading bridge — handles order execution, drawdown limits, position tracking.
"""
import MetaTrader5 as mt5
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class DemoBridge:
    """Handles all MT5 interactions for demo trading."""

    def __init__(self, config: dict):
        self.config = config
        self.audit_path = Path("data/live/execution_audit.csv")
        self.outcomes_path = Path("data/live/trade_outcomes.csv")
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    def initialize_and_validate(self) -> bool:
        """Initialize MT5 and block non-demo accounts."""
        if mt5.terminal_info() is None and not mt5.initialize():
            logger.error("MT5 Initialization failed")
            return False
        acc_info = mt5.account_info()
        if acc_info is None:
            logger.error("Could not retrieve account info")
            return False
        if acc_info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            logger.critical("LIVE ACCOUNT DETECTED! Blocked. Only DEMO accounts allowed.")
            mt5.shutdown()
            return False
        logger.info(f"Connected to DEMO account: {acc_info.login} | Balance: ${acc_info.balance:.2f}")
        return True

    def get_symbol(self, symbol_name: str) -> str:
        """Resolve symbol."""
        from broker.data_extractor import resolve_symbol
        return resolve_symbol(symbol_name)

    def check_daily_drawdown(self, max_dd_pct: float = 4.0) -> bool:
        """Check if daily drawdown limit is reached."""
        if not self.audit_path.exists():
            return True
        try:
            df = pd.read_csv(self.audit_path, parse_dates=["time"], on_bad_lines='skip')
            today = pd.Timestamp.now().normalize()
            daily_trades = df[(df["time"] >= today) & (df["status"].isin(["CLOSED_TP", "CLOSED_SL"]))]
            if daily_trades.empty:
                return True
            realized_pnl = daily_trades["pnl"].sum()
            acc_info = mt5.account_info()
            if not acc_info:
                return True
            drawdown_pct = (abs(realized_pnl) / acc_info.balance) * 100 if realized_pnl < 0 else 0
            if drawdown_pct >= max_dd_pct:
                logger.error(f"Daily Drawdown Limit Reached: {drawdown_pct:.2f}% (Max: {max_dd_pct}%)")
                return False
            return True
        except Exception as e:
            logger.error(f"Error checking drawdown: {e}")
            return True

    def check_positions_limit(self, symbol: str = None, max_positions: int = 2):
        """Check if max positions reached."""
        if symbol:
            positions = mt5.positions_get(symbol=symbol) or []
            count = len(positions)
        else:
            count = mt5.positions_total()
        if count >= max_positions:
            logger.warning(f"Max positions reached: {count}/{max_positions}")
            return False, count
        return True, count

    def check_daily_trade_limit(self, symbol: str, max_daily_trades: int = 5) -> tuple[bool, int]:
        """Limit new signals per symbol per day, including dry-run previews."""
        if max_daily_trades <= 0 or not self.audit_path.exists():
            return True, 0
        try:
            df = pd.read_csv(self.audit_path, parse_dates=["time"], on_bad_lines="skip")
            today = pd.Timestamp.now().normalize()
            statuses = ["PREVIEW", "EXECUTED"]
            mask = (
                (df["time"] >= today) &
                (df["symbol"].astype(str) == str(symbol)) &
                (df["status"].isin(statuses))
            )
            count = int(mask.sum())
            if count >= max_daily_trades:
                logger.warning(f"Daily trade limit reached for {symbol}: {count}/{max_daily_trades}")
                return False, count
            return True, count
        except Exception as e:
            logger.error(f"Error checking daily trade limit: {e}")
            return True, 0

    def get_live_tick(self, symbol: str):
        """Get current tick data."""
        return mt5.symbol_info_tick(symbol)

    def is_candle_already_traded(self, symbol: str, candle_time, allow_overlap: bool = False):
        """Prevent duplicate execution on same candle."""
        positions = mt5.positions_get(symbol=symbol) or []
        if not allow_overlap and len(positions) > 0:
            return True, "OVERLAP_BLOCKED"
        for pos in positions:
            pos_time = pd.to_datetime(pos.time, unit='s')
            if pos_time >= pd.to_datetime(candle_time):
                return True, f"DUPLICATE_CANDLE: {candle_time}"
        return False, ""

    def execute_signal(self, signal_row: dict, execute: bool = False) -> dict:
        """Main entry point for executing a signal on demo."""
        symbol_name = self.config.get("symbol", "US30")
        max_positions = self.config.get("max_positions_per_symbol", 2)
        max_daily_trades = self.config.get("max_daily_trades", 5)
        max_dd = self.config.get("max_daily_drawdown_pct", 4.0)

        try:
            symbol = self.get_symbol(symbol_name)
        except RuntimeError as e:
            logger.error(f"Symbol resolution failed: {e}")
            return {"success": False, "reason": "SYMBOL_RESOLUTION_FAILED"}

        tick = self.get_live_tick(symbol)
        if not tick:
            logger.error(f"No tick data for {symbol}")
            return {"success": False, "reason": "NO_TICK_DATA"}

        signal_type = signal_row.get("bias", "NONE")
        if signal_type not in ["BUY", "SELL"]:
            logger.info("No valid signal bias found")
            return {"success": False, "reason": "NO_SIGNAL"}

        if mt5.terminal_info() is None and not mt5.initialize():
            logger.error("MT5 not initialized")
            return {"success": False, "reason": "MT5_NOT_INITIALIZED"}
        if not self.check_daily_drawdown(max_dd):
            return {"success": False, "reason": "DAILY_DRAWDOWN_LIMIT"}
        positions_ok, pos_count = self.check_positions_limit(symbol, max_positions)
        if not positions_ok:
            return {"success": False, "reason": f"MAX_POSITIONS ({pos_count}/{max_positions})"}
        daily_ok, daily_count = self.check_daily_trade_limit(symbol, max_daily_trades)
        if not daily_ok:
            return {"success": False, "reason": f"MAX_DAILY_TRADES ({daily_count}/{max_daily_trades})"}
        candle_time = signal_row.get("time", datetime.now())
        is_dup, dup_reason = self.is_candle_already_traded(symbol, candle_time)
        if is_dup:
            logger.warning(f"Duplicate trade blocked: {dup_reason}")
            return {"success": False, "reason": dup_reason}

        acc_info = mt5.account_info()
        if not acc_info:
            return {"success": False, "reason": "NO_ACCOUNT_INFO"}
        balance = acc_info.balance
        risk_per_trade = self.config.get("risk_per_trade", 0.01)
        entry_price = signal_row.get("entry_price", tick.ask if signal_type == "BUY" else tick.bid)
        stop_loss = signal_row.get("stop_loss", 0)
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            return {"success": False, "reason": "NO_SYMBOL_INFO"}
        if stop_loss and entry_price:
            risk_distance = abs(entry_price - stop_loss)
            lot = self._lot_size(balance, risk_per_trade, risk_distance, symbol_info)
        else:
            lot = symbol_info.volume_min or 0.01

        def norm_price(p):
            if p is None or (isinstance(p, float) and pd.isna(p)):
                return 0.0
            return round(p, symbol_info.digits)

        price = tick.ask if signal_type == "BUY" else tick.bid
        price = norm_price(price)
        sl = norm_price(signal_row.get("stop_loss", 0))
        tp = norm_price(signal_row.get("take_profit", 0))
        order_type = mt5.ORDER_TYPE_BUY if signal_type == "BUY" else mt5.ORDER_TYPE_SELL
        request = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": lot,
            "type": order_type, "price": price, "sl": sl, "tp": tp,
            "deviation": 50, "magic": 202504,
            "comment": f"ATS_{symbol_name}_{signal_type}",
            "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC,
        }
        logger.info(f"ORDER PREVIEW: {symbol} {signal_type} | Lot: {lot:.2f} | Price: {price} | SL: {sl} | TP: {tp}")

        if not execute:
            self._log_audit({"time": datetime.now(), "signal_time": candle_time,
                             "symbol": symbol, "side": signal_type,
                             "lot": lot, "price": price, "sl": sl, "tp": tp,
                             "status": "PREVIEW",
                             "signal": signal_row.get("signal", ""),
                             "smc_score": signal_row.get("smc_score", ""),
                             "setup_type": signal_row.get("setup_type", ""),
                             "candle_pattern": signal_row.get("bull_pattern_name", signal_row.get("bear_pattern_name", ""))})
            return {"success": True, "preview": True, "request": request,
                    "lot": lot, "symbol": symbol, "price": price, "sl": sl, "tp": tp}

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            error_map = {10016: "INVALID_STOPS", 10014: "INVALID_VOLUME",
                         10015: "INVALID_PRICE", 10030: "UNSUPPORTED_FILLING"}
            error_msg = error_map.get(result.retcode, f"Error {result.retcode}")
            logger.error(f"Order failed: {error_msg}")
            self._log_audit({"time": datetime.now(), "symbol": symbol, "side": signal_type,
                             "lot": lot, "price": price, "status": "FAILED",
                             "retcode": result.retcode, "reason": error_msg})
            return {"success": False, "reason": error_msg}

        logger.info(f"ORDER EXECUTED! {symbol} {signal_type} | Ticket: {result.deal} | Lot: {lot:.2f}")
        self._log_audit({"time": datetime.now(), "signal_time": candle_time,
                         "symbol": symbol, "side": signal_type,
                         "lot": lot, "price": price, "sl": sl, "tp": tp,
                         "status": "EXECUTED", "ticket": result.deal, "retcode": result.retcode,
                         "signal": signal_row.get("signal", ""),
                         "smc_score": signal_row.get("smc_score", ""),
                         "setup_type": signal_row.get("setup_type", ""),
                         "candle_pattern": signal_row.get("bull_pattern_name", signal_row.get("bear_pattern_name", ""))})
        return {"success": True, "ticket": result.deal, "lot": lot, "symbol": symbol, "price": price}

    @staticmethod
    def _lot_size(balance: float, risk_per_trade: float, risk_distance: float, symbol_info) -> float:
        if risk_distance <= 0:
            return symbol_info.volume_min or 0.01
        tick_size = symbol_info.trade_tick_size or 0
        tick_value = symbol_info.trade_tick_value or 0
        if tick_size <= 0 or tick_value <= 0:
            return symbol_info.volume_min or 0.01
        risk_amount = balance * risk_per_trade
        value_per_lot = (risk_distance / tick_size) * tick_value
        if value_per_lot <= 0:
            return symbol_info.volume_min or 0.01
        raw = risk_amount / value_per_lot
        min_lot = symbol_info.volume_min or 0.01
        max_lot = symbol_info.volume_max or 100.0
        step = symbol_info.volume_step or 0.01
        lot = max(min_lot, min(max_lot, raw))
        return round(round(lot / step) * step, 2)

    def _log_audit(self, entry: dict):
        df = pd.DataFrame([entry])
        header = not self.audit_path.exists()
        df.to_csv(self.audit_path, mode='a', index=False, header=header)

    def sync_closed_trades(self):
        """Detect closed trades from MT5 history for ML feedback."""
        if not self.audit_path.exists():
            return
        try:
            audit_df = pd.read_csv(self.audit_path, parse_dates=["time"], on_bad_lines='skip')
            executed = audit_df[audit_df["status"] == "EXECUTED"].copy()
            if self.outcomes_path.exists():
                outcomes_df = pd.read_csv(self.outcomes_path, parse_dates=["entry_time"])
                executed = executed[~executed["time"].isin(outcomes_df["entry_time"])]
            if executed.empty:
                return
            history = mt5.history_deals_get((datetime.now() - timedelta(days=7)).timestamp(),
                                             datetime.now().timestamp())
            if not history:
                return
            deals = pd.DataFrame(list(history))
            deals['time'] = pd.to_datetime(deals['time'], unit='s')
            new_outcomes = []
            for _, trade in executed.iterrows():
                match = deals[deals['entry'] == 1]
                if not match.empty:
                    outcome = match.iloc[0]
                    new_outcomes.append({"entry_time": trade["time"], "exit_time": outcome["time"],
                                         "pnl": outcome["profit"], "symbol": trade.get("symbol", ""),
                                         "side": trade.get("side", "")})
            if new_outcomes:
                df = pd.DataFrame(new_outcomes)
                df.to_csv(self.outcomes_path, mode='a', index=False, header=not self.outcomes_path.exists())
                logger.info(f"Synced {len(new_outcomes)} closed trades for ML feedback")
        except Exception as e:
            logger.error(f"Error syncing trades: {e}")

    def shutdown(self):
        mt5.shutdown()
        logger.info("MT5 disconnected")
