# ═══════════════════════════════════════════════════════════════════
#  utils/notifier.py  —  Instant Telegram alerts (non-blocking)
#  Signal is sent THE MOMENT it fires, before order placement.
# ═══════════════════════════════════════════════════════════════════
import threading, requests
from config.settings import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
from utils.logger import get_logger

log = get_logger("Notifier")


def _fire(msg: str):
    """Send in background thread — never blocks the trading loop."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    def _go():
        try:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                json={"chat_id": TELEGRAM_CHAT_ID, "text": msg,
                      "parse_mode": "HTML"}, timeout=6)
        except Exception as e:
            log.warning(f"Telegram: {e}")
    threading.Thread(target=_go, daemon=True).start()


def signal_alert(symbol, direction, mode, price, sl, tp, score, pattern, reason):
    arrow = "🟢 BUY  📈" if direction == "BUY" else "🔴 SELL 📉"
    rr    = round(abs(tp - price) / max(abs(price - sl), 1e-9), 2)
    _fire(
        f"⚡ <b>SIGNAL [{mode.upper()}]</b>\n"
        f"{arrow}\n"
        f"Asset   : <b>{symbol}</b>\n"
        f"Pattern : {pattern}\n"
        f"Price   : {price:.2f}\n"
        f"SL      : {sl:.2f}\n"
        f"TP      : {tp:.2f}\n"
        f"R:R     : 1:{rr}\n"
        f"Score   : {score}/10\n"
        f"Reason  : {reason}"
    )

def trade_opened(symbol, direction, mode, price, sl, tp, lot):
    a = "📈" if direction == "BUY" else "📉"
    _fire(f"{a} <b>TRADE OPENED [{mode.upper()}]</b>\n"
          f"<b>{symbol}</b> {direction} | Lot {lot}\n"
          f"Entry {price:.2f} | SL {sl:.2f} | TP {tp:.2f}")

def trade_closed(symbol, pnl, reason=""):
    e = "✅" if pnl >= 0 else "❌"
    _fire(f"{e} <b>CLOSED {symbol}</b>  P&L: <b>{pnl:+.2f} USD</b>\n{reason}")

def daily_halt(reason):
    _fire(f"🚨 <b>TRADING HALTED</b>\n{reason}")

def ml_update(symbol, acc, n):
    _fire(f"🧠 <b>ML Updated [{symbol}]</b>  Acc={acc:.1f}%  Trades={n}")

def startup():
    _fire("🤖 <b>US30 &amp; NAS100 ATS — ONLINE</b>\n"
          "Scalp M5 | Swing H1 | ML-Adaptive | Sniper Entries")
