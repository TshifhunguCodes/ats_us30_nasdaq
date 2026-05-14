# ═══════════════════════════════════════════════════════════════════
#  main.py  —  US30 & NASDAQ Autonomous Trading System
#
#  Architecture:
#    • Scalp loop  : every 30 s  — M5 signals
#    • Swing loop  : every 60 s  — H1 signals
#    • Risk loop   : every 15 s  — trailing stops, break-even
#    • Journal sync: every 60 s  — detect closed trades, ML feedback
#    • ML retrain  : every 50 closed trades (per asset)
#
#  Start: python main.py
#  Dashboard (separate terminal): python utils/dashboard.py
# ═══════════════════════════════════════════════════════════════════
import sys, time, traceback
from datetime import datetime

from broker     import MT5Connector
from core       import SignalEngine, Executor
from risk       import RiskManager
from strategies import US30Strategy, NasdaqStrategy
from data       import TradeJournal
from utils      import get_logger, is_weekend, startup

log = get_logger("ATS_MAIN")

SCALP_INTERVAL  = 30    # seconds
SWING_INTERVAL  = 60
RISK_INTERVAL   = 15
SYNC_INTERVAL   = 60
SUMMARY_INTERVAL= 3600  # 1 hour


def main():
    log.info("=" * 60)
    log.info("  US30 & NASDAQ ATS  --  STARTING UP")
    log.info("=" * 60)

    # ── Bootstrap ─────────────────────────────────────────────────
    conn    = MT5Connector()
    if not conn.connect():
        log.critical("Cannot connect to MT5. Check credentials in .env")
        sys.exit(1)

    engine   = SignalEngine(conn)
    risk     = RiskManager(conn)
    executor = Executor(conn, risk)
    journal  = TradeJournal()

    us30_s   = US30Strategy(engine, risk, conn)
    nas_s    = NasdaqStrategy(engine, risk, conn)

    journal.register_strategy("US30",   us30_s)
    journal.register_strategy("NAS100", nas_s)

    # ── Pre-train ML on historical data ───────────────────────────
    log.info("Pre-training ML models on historical data…")
    try:
        us30_s.pretrain(n_bars=1500)
        nas_s.pretrain(n_bars=1500)
    except Exception as e:
        log.warning(f"Pre-train failed (non-critical): {e}")

    startup()

    log.info("✓ System ready. Entering main loops.")
    log.info("  Scalp: M5 every 30s | Swing: H1 every 60s")

    # ── Timers ────────────────────────────────────────────────────
    t_scalp   = 0
    t_swing   = 0
    t_risk    = 0
    t_sync    = 0
    t_summary = 0

    try:
        while True:
            now = time.time()

            # ── Weekend guard ──────────────────────────────────────
            if is_weekend():
                log.info("Weekend — sleeping 30 min.")
                time.sleep(1800)
                continue

            # ── Daily halt guard ───────────────────────────────────
            if risk.is_halted():
                time.sleep(300)
                continue

            # ── RISK: trailing stops + break-even ──────────────────
            if now - t_risk >= RISK_INTERVAL:
                t_risk = now
                try:
                    risk.manage_open_positions()
                except Exception as e:
                    log.error(f"Risk loop error: {e}")

            # ── JOURNAL SYNC: detect closed trades ─────────────────
            if now - t_sync >= SYNC_INTERVAL:
                t_sync = now
                try:
                    journal.sync_closed_positions(conn)
                except Exception as e:
                    log.error(f"Journal sync error: {e}")

            # ── SCALP LOOP ─────────────────────────────────────────
            if now - t_scalp >= SCALP_INTERVAL:
                t_scalp = now
                _run_scalp(us30_s, nas_s, executor, journal, conn)

            # ── SWING LOOP ─────────────────────────────────────────
            if now - t_swing >= SWING_INTERVAL:
                t_swing = now
                _run_swing(us30_s, nas_s, executor, journal, conn)

            # ── HOURLY SUMMARY ─────────────────────────────────────
            if now - t_summary >= SUMMARY_INTERVAL:
                t_summary = now
                journal.print_summary()

            time.sleep(1)

    except KeyboardInterrupt:
        log.info("Shutdown requested by user.")
    except Exception as e:
        log.critical(f"Fatal error: {e}")
        log.critical(traceback.format_exc())
    finally:
        journal.print_summary()
        conn.disconnect()
        log.info("ATS shut down cleanly.")


# ── Scalp runner ──────────────────────────────────────────────────

def _run_scalp(us30_s, nas_s, executor, journal, conn):
    for strat, sym in [(us30_s, "US30"), (nas_s, "NAS100")]:
        try:
            sig = strat.run_scalp()
            if sig and sig.direction != "NONE":
                ticket = executor.execute(sig)
                if ticket:
                    tick  = conn.get_tick(sig.symbol)
                    price = (tick["ask"] if sig.direction == "BUY"
                             else tick["bid"]) if tick else sig.price
                    journal.record_open(
                        ticket, sig.symbol, "SCALP", sig.direction,
                        sig.pattern, 0.01, price,
                        sig.sl, sig.tp, sig.score, sig.reason)
        except Exception as e:
            log.error(f"Scalp [{sym}] error: {e}")


# ── Swing runner ──────────────────────────────────────────────────

def _run_swing(us30_s, nas_s, executor, journal, conn):
    for strat, sym in [(us30_s, "US30"), (nas_s, "NAS100")]:
        try:
            sig = strat.run_swing()
            if sig and sig.direction != "NONE":
                ticket = executor.execute(sig)
                if ticket:
                    tick  = conn.get_tick(sig.symbol)
                    price = (tick["ask"] if sig.direction == "BUY"
                             else tick["bid"]) if tick else sig.price
                    journal.record_open(
                        ticket, sig.symbol, "SWING", sig.direction,
                        sig.pattern, 0.01, price,
                        sig.sl, sig.tp, sig.score, sig.reason)
        except Exception as e:
            log.error(f"Swing [{sym}] error: {e}")


if __name__ == "__main__":
    main()
