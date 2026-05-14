# ═══════════════════════════════════════════════════════════════════
#  utils/dashboard.py  —  Live CLI dashboard (run in separate terminal)
#  Usage:  python utils/dashboard.py
# ═══════════════════════════════════════════════════════════════════
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import datetime
from broker import MT5Connector
from data import TradeJournal
from config.settings import SYMBOLS


def cls():
    os.system("cls" if os.name == "nt" else "clear")

def bar(val, max_val=10, width=20) -> str:
    filled = int(val / max_val * width)
    return "█" * filled + "░" * (width - filled)


def render(conn: MT5Connector, journal: TradeJournal):
    cls()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    bal = conn.get_balance()
    eq  = conn.get_equity()
    fl  = eq - bal
    pnl_color = "+" if fl >= 0 else ""

    print("╔══════════════════════════════════════════════════════╗")
    print("║       US30 & NASDAQ ATS  —  Live Dashboard           ║")
    print(f"║  {now}                         ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"║  Balance    : ${bal:>12,.2f}                       ║")
    print(f"║  Equity     : ${eq:>12,.2f}                       ║")
    print(f"║  Float P&L  : {pnl_color}{fl:>12,.2f}                       ║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Open Positions                                      ║")

    for name, sym in SYMBOLS.items():
        positions = conn.get_open_positions(sym)
        if not positions:
            print(f"║  {name:<8} : — no open position —                    ║")
        for p in positions:
            mode = "SCALP" if "SC" in (p.comment or "") else "SWING"
            typ  = "BUY " if p.type == 0 else "SELL"
            pnl  = p.profit
            sign = "+" if pnl >= 0 else ""
            print(f"║  {name:<8} : {typ} {p.volume:>4} lot | "
                  f"P&L: {sign}{pnl:>8.2f}  ║")

    stats = journal.summary()
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Session Stats                                       ║")
    if stats and stats.get("total_trades", 0) > 0:
        wr  = stats.get("win_rate_%", 0)
        pnl = stats.get("net_pnl", 0)
        n   = stats.get("total_trades", 0)
        rr  = stats.get("avg_rr", 0)
        print(f"║  Trades  : {n:<6}  Win Rate : {wr:.1f}%  "
              f"Avg RR : {rr:.2f}       ║")
        sign = "+" if pnl >= 0 else ""
        print(f"║  Net P&L : {sign}{pnl:>10.2f} USD                        ║")
        bm = stats.get("by_mode", {})
        for m, p in bm.items():
            print(f"║  [{m:<5}]  P&L: {p:>10.2f}                             ║")
    else:
        print("║  No trades yet.                                      ║")
    print("╚══════════════════════════════════════════════════════╝")
    print("  Press Ctrl+C to exit")


if __name__ == "__main__":
    conn    = MT5Connector()
    if not conn.connect():
        print("MT5 connection failed.")
        sys.exit(1)
    journal = TradeJournal()
    try:
        while True:
            render(conn, journal)
            time.sleep(5)
    except KeyboardInterrupt:
        conn.disconnect()
        print("\nDashboard closed.")
