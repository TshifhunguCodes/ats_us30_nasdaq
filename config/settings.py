# ═══════════════════════════════════════════════════════════════════
#  config/settings.py  —  MASTER CONFIGURATION
#  Assets: US30 (Dow Jones) + NAS100 (Nasdaq)
#  Modes:  SCALP (M5)  +  SWING (H1)
# ═══════════════════════════════════════════════════════════════════
import os
from dotenv import load_dotenv
load_dotenv()

# ── MT5 connection ────────────────────────────────────────────────
MT5_LOGIN    = int(os.getenv("MT5_LOGIN",    "0"))
MT5_PASSWORD = os.getenv("MT5_PASSWORD",     "password")
MT5_SERVER   = os.getenv("MT5_SERVER",       "MetaQuotes-Demo")
MT5_PATH     = os.getenv("MT5_PATH",         r"C:\Program Files\MetaTrader 5\terminal64.exe")

# ── Assets traded (ONLY these two) ───────────────────────────────
SYMBOLS = {
    "US30":   "US30",     # Dow Jones 30 — adjust to your broker: DJ30, DJIA, US30Cash
    "NASDAQ": "NAS100",   # Nasdaq 100 — may be: US100, NDX, NAS100Cash
}

# ── Timeframe map ─────────────────────────────────────────────────
TF = {
    "trend":   "H4",   # macro trend direction
    "swing":   "H1",   # swing entries (swing-to-swing)
    "entry":   "M15",  # entry confluence
    "scalp":   "M5",   # scalp entries
}

# ── Session filters (UTC) ─────────────────────────────────────────
# Both US30 and Nasdaq are US indices — best during NY session
# Pre-market volatility can be traded too (13:00 UTC open)
SESSIONS = {
    "US30":   {"start": "08:00", "end": "21:00"},   # London open + full NY
    "NAS100": {"start": "08:00", "end": "21:00"},
}

# ── Risk parameters ───────────────────────────────────────────────
RISK_PER_TRADE_PCT    = 1.0    # % of balance per trade
MAX_DAILY_LOSS_PCT    = 4.0    # halt after this daily drawdown
MAX_OPEN_TRADES       = 4      # max across both assets (2 scalp + 2 swing)
MAX_TRADES_PER_SYMBOL = 2      # max per asset at one time

TRAILING_STOP_ENABLED = True
TRAILING_STOP_POINTS  = 50     # in broker points — adjust per asset

# ── ATR SL/TP multipliers (separate for scalp vs swing) ──────────
SCALP_SL_ATR = 1.2
SCALP_TP_ATR = 2.2    # R:R ≈ 1.83

SWING_SL_ATR = 1.8
SWING_TP_ATR = 3.6    # R:R = 2.0

# ── Indicator parameters ──────────────────────────────────────────
EMA_FAST   = 8
EMA_SLOW   = 21
EMA_TREND  = 50
EMA_200    = 200

RSI_PERIOD = 14
RSI_OB     = 70
RSI_OS     = 30

MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

BB_PERIOD = 20
BB_STD    = 2.0

ATR_PERIOD = 14
ADX_PERIOD = 14
ADX_MIN    = 20       # minimum ADX to consider trend tradeable

STOCH_K = 14
STOCH_D = 3

# ── Signal quality thresholds ─────────────────────────────────────
MIN_SCORE_SCALP = 6   # out of 10
MIN_SCORE_SWING = 7   # out of 10

# ── ML / RL settings ──────────────────────────────────────────────
MODEL_DIR           = os.path.join(os.path.dirname(__file__), "..", "intelligence", "models")
ML_RETRAIN_INTERVAL = 50    # retrain every N closed trades
RL_LEARNING_RATE    = 0.01
RL_DISCOUNT         = 0.95
RL_EPSILON          = 0.15   # exploration rate (decays over time)
RL_EPSILON_MIN      = 0.02
RL_EPSILON_DECAY    = 0.995

# ── Execution ─────────────────────────────────────────────────────
MAGIC_NUMBER = 20250511
SLIPPAGE     = 15

# ── Notifications ─────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID",   "")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
