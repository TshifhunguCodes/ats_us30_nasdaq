# US30 & NASDAQ Autonomous Trading System

Full Python ATS trading **US30 (Dow Jones)** and **NAS100 (Nasdaq)** via MetaTrader 5.  
Scalp on M5 · Swing on H1 · ML-Adaptive · Sniper Entries · Instant Telegram Alerts

---

## System Architecture

```
ats_us30_nas/
├── main.py                        ← Orchestrator (scalp + swing loops)
├── config/settings.py             ← All parameters
├── broker/mt5_connector.py        ← Full MT5 API wrapper
├── core/
│   ├── indicators.py              ← EMA, RSI, MACD, BB, ATR, ADX, Stoch
│   ├── market_structure.py        ← Trend, exhaustion, pullback vs retrace, BOS/CHoCH
│   ├── signal_engine.py           ← 3-layer sniper signal (H4→M15→M5 / H4→H1)
│   └── executor.py                ← Signal→Order + instant Telegram alert
├── risk/risk_manager.py           ← Lot sizing, daily halt, trailing stop, break-even
├── strategies/
│   ├── us30_strategy.py           ← US30 strategy + ML gate
│   └── nasdaq_strategy.py        ← Nasdaq strategy + VWAP filter + ML gate
├── intelligence/
│   ├── feature_builder.py         ← Chart→feature vectors for ML
│   ├── supervised_model.py        ← Random Forest (offline, no API)
│   ├── rl_agent.py                ← Q-Learning RL agent (learns from results)
│   └── adaptive_filter.py        ← RF + RL combined gate
├── data/
│   ├── trade_journal.py           ← CSV journal + ML feedback loop
│   └── backtester.py              ← Offline backtest from CSV
├── utils/
│   ├── logger.py                  ← Coloured console + file logs
│   ├── notifier.py                ← Instant Telegram (non-blocking thread)
│   ├── time_utils.py              ← Session + weekend guards
│   └── dashboard.py               ← Live CLI dashboard
└── tests/                         ← Full pytest suite (40+ tests)
```

---

## Signal Logic

### Scalp (M5) — 3 Layers
| Layer | TF | Role |
|-------|----|------|
| H4 Trend Filter | H4 | EMA stack + ADX → macro direction |
| M15 Confluence | M15 | MACD cross + RSI + Stoch → entry zone |
| M5 Sniper Entry | M5 | Engulfing / pin bar / momentum candle |

### Swing (H1) — 2 Layers
| Layer | TF | Role |
|-------|----|------|
| H4 Trend Filter | H4 | EMA stack + ADX + strength check |
| H1 Structure Entry | H1 | Swing level bounce + MACD turn + candle |

---

## Pattern Detection

| Pattern | Depth | Description |
|---------|-------|-------------|
| **PULLBACK** | < 23.6% | Shallow, fast, 1–3 candles off EMA8/21 |
| **RETRACEMENT** | 38.2–61.8% | Deeper correction to Fibonacci zone |
| **DEEP_RETRACE** | 61.8–78.6% | Last-chance continuation entry |
| **CONTINUATION** | 0% (new high/low) | Momentum entry, price breaking out |
| **REVERSAL** | > 78.6% | Structure broken — counter-trend |

---

## ML / AI (Fully Offline — No API Key)

### Random Forest (Supervised)
- Trains on real OHLCV bars → learns which indicator combos precede moves
- Retrains automatically every 50 closed trades
- Persists to disk — knowledge survives restarts

### Q-Learning RL Agent (Reinforcement)
- Actions: BUY / SELL / HOLD
- Reward: actual trade P&L
- Epsilon-greedy exploration, decays over time
- Q-table saved to disk per symbol

### Adaptive Filter
- RF + RL must both agree (or abstain) for signal to pass
- If either vetoes the direction with > 60% confidence → trade blocked
- System literally learns what works and what doesn't from real results

---

## Risk Management

| Feature | Detail |
|---------|--------|
| Lot sizing | Fixed-fractional: 1% balance per trade |
| Scalp SL/TP | 1.2× ATR / 2.2× ATR (R:R ≈ 1.83) |
| Swing SL/TP | 1.8× ATR / 3.6× ATR (R:R = 2.0) |
| Daily halt | Stops all trading if daily drawdown ≥ 4% |
| Trailing stop | Moves SL every 15s to lock in profit |
| Break-even | Moves SL to entry once 3× buffer in profit |
| Max trades | 4 total / 2 per asset |

---

## Session Filters

| Asset | Session (UTC) | Why |
|-------|--------------|-----|
| US30 | 08:00–21:00 | London open + full NY session |
| NAS100 | 08:00–21:00 | Pre-market + full NY session |

No trading on weekends. Friday positions closed after 20:00 UTC.

---

## Setup

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Edit .env — add MT5 login, password, server, path
```

### 3. Verify symbol names for your broker
Open `config/settings.py`:
```python
SYMBOLS = {
    "US30":   "US30",    # try: DJ30, DJIA, US30Cash, Wall Street
    "NASDAQ": "NAS100",  # try: US100, NDX, NAS100Cash, Nasdaq
}
```

### 4. Run tests (no MT5 needed)
```bash
pytest
```

### 5. Start bot
```bash
python main.py
```

### 6. Live dashboard (separate terminal)
```bash
python utils/dashboard.py
```

### 7. Backtest
```bash
# CSV must have columns: time, open, high, low, close, volume
python data/backtester.py --symbol US30 --file us30_m5.csv --mode SCALP
python data/backtester.py --symbol NAS100 --file nas_h1.csv --mode SWING
```

---

## Telegram Alerts

Set in `.env`:
```
TELEGRAM_BOT_TOKEN=your_token
TELEGRAM_CHAT_ID=your_chat_id
```

Alerts sent:
- ⚡ Signal fired (BEFORE order placement)
- 📈 Trade opened (entry, SL, TP, R:R)
- ✅/❌ Trade closed (P&L)
- 🧠 ML model updated
- 🚨 Daily halt triggered

---

## Key Config (`config/settings.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RISK_PER_TRADE_PCT` | 1.0 | % balance per trade |
| `MAX_DAILY_LOSS_PCT` | 4.0 | Daily halt threshold |
| `SCALP_SL_ATR` | 1.2 | Scalp SL = ATR × this |
| `SCALP_TP_ATR` | 2.2 | Scalp TP = ATR × this |
| `SWING_SL_ATR` | 1.8 | Swing SL = ATR × this |
| `SWING_TP_ATR` | 3.6 | Swing TP = ATR × this |
| `ADX_MIN` | 20 | Minimum trend strength |
| `MIN_SCORE_SCALP` | 6 | Min signal score (0–10) |
| `MIN_SCORE_SWING` | 7 | Min signal score (0–10) |
| `RL_EPSILON` | 0.15 | RL exploration rate |
| `ML_RETRAIN_INTERVAL` | 50 | Retrain after N trades |

---

## Disclaimer

For educational purposes. Always test on a **demo account** first.  
Past performance does not guarantee future results.
