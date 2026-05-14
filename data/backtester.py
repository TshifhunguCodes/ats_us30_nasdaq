# ═══════════════════════════════════════════════════════════════════
#  data/backtester.py  —  Offline backtester
#
#  Usage:
#    python data/backtester.py --symbol US30 --file us30_m5.csv
# ═══════════════════════════════════════════════════════════════════
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from core.indicators import compute_all
from core.market_structure import MarketStructure
from config.settings import (RSI_OB, RSI_OS, ADX_MIN,
                              SCALP_SL_ATR, SCALP_TP_ATR,
                              SWING_SL_ATR, SWING_TP_ATR,
                              RISK_PER_TRADE_PCT)
from utils.logger import get_logger

log  = get_logger("Backtester")
_ms  = MarketStructure()


class Backtester:

    def __init__(self, symbol: str, balance: float = 10_000.0,
                 mode: str = "SCALP"):
        self.symbol  = symbol
        self.balance = balance
        self.initial = balance
        self.mode    = mode
        self.trades: list = []

    def run(self, df: pd.DataFrame) -> dict:
        d = compute_all(df)
        in_trade = False
        direction = entry = sl = tp = lot = 0

        for i in range(100, len(d)):
            row  = d.iloc[i]
            hist = d.iloc[:i+1]

            if in_trade:
                if direction == "BUY":
                    if row["Low"] <= sl:
                        pnl = (sl - entry) * lot; self._log(d.index[i], direction, entry, sl, pnl, "SL"); in_trade = False
                    elif row["High"] >= tp:
                        pnl = (tp - entry) * lot; self._log(d.index[i], direction, entry, tp, pnl, "TP"); in_trade = False
                else:
                    if row["High"] >= sl:
                        pnl = (entry - sl) * lot; self._log(d.index[i], direction, entry, sl, pnl, "SL"); in_trade = False
                    elif row["Low"] <= tp:
                        pnl = (entry - tp) * lot; self._log(d.index[i], direction, entry, tp, pnl, "TP"); in_trade = False
                continue

            sig = self._signal(hist)
            if sig == "NONE":
                continue

            trend = _ms.analyse_trend(hist)
            pa    = _ms.analyse_price_action(hist, trend)
            if not pa.valid_entry:
                continue

            atr   = float(row["atr"])
            price = float(row["Close"])
            sm, tm = (SCALP_SL_ATR, SCALP_TP_ATR) if self.mode == "SCALP" \
                     else (SWING_SL_ATR, SWING_TP_ATR)

            if sig == "BUY":
                sl_p = price - atr * sm
                tp_p = price + atr * tm
            else:
                sl_p = price + atr * sm
                tp_p = price - atr * tm

            lot      = self._lot(abs(price - sl_p))
            direction = sig
            entry    = price
            sl       = sl_p
            tp       = tp_p
            in_trade = True

        return self._summary()

    def _signal(self, df: pd.DataFrame) -> str:
        r  = df.iloc[-1]
        r1 = df.iloc[-2] if len(df) > 1 else r
        bull = (r["ema8"] > r["ema21"] > r["ema50"] and
                RSI_OS < float(r["rsi"]) < 62 and
                float(r1["macd_hist"]) < 0 < float(r["macd_hist"]) and
                float(r["adx"]) >= ADX_MIN)
        bear = (r["ema8"] < r["ema21"] < r["ema50"] and
                38 < float(r["rsi"]) < RSI_OB and
                float(r1["macd_hist"]) > 0 > float(r["macd_hist"]) and
                float(r["adx"]) >= ADX_MIN)
        if bull: return "BUY"
        if bear: return "SELL"
        return "NONE"

    def _lot(self, sl_dist: float) -> float:
        risk  = self.balance * RISK_PER_TRADE_PCT / 100
        value = sl_dist * 0.1
        return max(0.01, round(risk / max(value, 0.01), 2))

    def _log(self, ts, direction, entry, exit_p, pnl, typ):
        self.balance += pnl
        self.trades.append({"time": ts, "direction": direction,
                             "entry": round(entry,2), "exit": round(exit_p,2),
                             "pnl": round(pnl,2), "type": typ,
                             "balance": round(self.balance,2)})

    def _summary(self) -> dict:
        if not self.trades:
            log.info("No trades generated.")
            return {}
        df   = pd.DataFrame(self.trades)
        wins = df[df["pnl"] > 0]
        dd   = self._maxdd(df["balance"])
        res  = {
            "symbol":    self.symbol, "mode": self.mode,
            "trades":    len(df),
            "win_rate%": round(len(wins)/len(df)*100, 1),
            "net_pnl":   round(df["pnl"].sum(), 2),
            "return%":   round((self.balance-self.initial)/self.initial*100, 2),
            "maxDD%":    round(dd, 2),
            "pf":        self._pf(df),
            "avg_win":   round(wins["pnl"].mean(), 2) if len(wins) else 0,
            "avg_loss":  round(df[df["pnl"]<0]["pnl"].mean(), 2) if len(df[df["pnl"]<0]) else 0,
        }
        for k, v in res.items():
            log.info(f"  {k:<14}: {v}")
        return res

    @staticmethod
    def _maxdd(b: pd.Series) -> float:
        roll = b.cummax()
        return float(((roll - b) / roll * 100).max())

    @staticmethod
    def _pf(df: pd.DataFrame) -> float:
        gw = df[df["pnl"] > 0]["pnl"].sum()
        gl = abs(df[df["pnl"] < 0]["pnl"].sum())
        return round(gw / gl, 2) if gl else float("inf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol",  default="US30")
    ap.add_argument("--file",    required=True)
    ap.add_argument("--balance", type=float, default=10000.0)
    ap.add_argument("--mode",    default="SCALP", choices=["SCALP","SWING"])
    args = ap.parse_args()

    data = pd.read_csv(args.file, parse_dates=["time"], index_col="time")
    data.columns = [c.capitalize() for c in data.columns]
    Backtester(args.symbol, args.balance, args.mode).run(data)
