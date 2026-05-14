#!/usr/bin/env python3
"""
ATS US30 & NASDAQ -- Main Entry Point
Data pipeline, backtest engine, and demo bridge orchestrator.
"""
import argparse
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

from broker.data_extractor import download_historical_data, resolve_symbol, get_data_range
from data.cleaning_agent import clean_all_symbols
from features.pipeline_transforms import prepare_backtest_data, run_full_pipeline
from data.backtester_engine import run_full_backtest
from broker.demo_bridge import DemoBridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("main_ats")


def parse_args():
    parser = argparse.ArgumentParser(description="ATS US30 & NASDAQ")
    parser.add_argument("--mode", choices=["download", "clean", "pipeline", "backtest", "live", "all"],
                        default="all")
    parser.add_argument("--symbols", nargs="+", default=["US30", "NAS100"],
                        help="Symbols to trade")
    parser.add_argument("--years", type=float, default=2.0, help="Years of history to download")
    parser.add_argument("--execute", action="store_true", help="Execute live orders (demo only)")
    parser.add_argument("--once", action="store_true", help="Run one live scan cycle and exit")
    parser.add_argument("--poll-seconds", type=int, default=30, help="Seconds between live cycles")
    parser.add_argument("--lookback-days", type=int, default=7, help="Live data lookback in days")
    parser.add_argument("--smc-min-score", type=int, default=60, help="Minimum SMC score for live signals")
    parser.add_argument("--sl-atr", type=float, default=2.5, help="Live stop-loss ATR multiplier")
    parser.add_argument("--tp-atr", type=float, default=2.5, help="Live take-profit ATR multiplier")
    parser.add_argument("--max-daily-trades", type=int, default=5,
                        help="Maximum executed/previewed SMC trades per symbol per day")
    parser.add_argument("--initial-balance", type=float, default=10_000.0,
                        help="Backtest initial balance")
    parser.add_argument("--login", type=int, default=0, help="MT5 Login")
    parser.add_argument("--password", type=str, default="", help="MT5 Password")
    parser.add_argument("--server", type=str, default="MetaQuotes-Demo", help="MT5 Server")
    return parser.parse_args()


def init_mt5(args):
    """Initialize MT5 with credentials if provided."""
    if args.login and args.password:
        return mt5.initialize(login=args.login, password=args.password, server=args.server)
    return mt5.initialize()


def validate_demo_account() -> bool:
    """Ensure connected account is demo before any live monitoring/execution."""
    acc_info = mt5.account_info()
    if acc_info is None:
        logger.critical("Could not retrieve MT5 account info")
        return False
    if acc_info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        logger.critical("LIVE ACCOUNT DETECTED! Blocked. Only DEMO accounts are allowed.")
        return False
    logger.info(f"Connected to DEMO account: {acc_info.login} | Balance: ${acc_info.balance:.2f}")
    return True


def latest_closed_pipeline_row(pipeline: pd.DataFrame) -> pd.Series:
    """Use the last fully closed M5 candle, not the still-forming current candle."""
    if len(pipeline) < 2:
        return pipeline.iloc[-1]
    return pipeline.iloc[-2]


def is_live_smc_signal(row: pd.Series, min_score: int) -> bool:
    """Live signal gate aligned with the tuned historical SMC profile."""
    return (
        row.get("signal") == "SMC_SETUP"
        and row.get("bias") in ("BUY", "SELL")
        and float(row.get("smc_score", 0)) >= min_score
    )


def build_live_signal_row(row: pd.Series, sl_atr: float, tp_atr: float) -> dict:
    """Build a DemoBridge-ready signal dict from a pipeline SMC row."""
    signal_row = row.to_dict()
    atr = max(float(row.get("atr", 0) or 0), 5.0)
    stop_dist = atr * sl_atr
    tp_dist = atr * tp_atr
    entry = float(row["close"])
    signal_row["entry_price"] = entry
    if row["bias"] == "BUY":
        signal_row["stop_loss"] = entry - stop_dist
        signal_row["take_profit"] = entry + tp_dist
    else:
        signal_row["stop_loss"] = entry + stop_dist
        signal_row["take_profit"] = entry - tp_dist
    return signal_row


def run_download(args):
    """Step 1: Download historical data from MT5."""
    print("\n" + "=" * 60)
    print("STEP 1: DOWNLOAD HISTORICAL DATA FROM MT5")
    print("=" * 60)
    print(f"Symbols: {args.symbols} | Years: {args.years}")
    if not init_mt5(args):
        logger.error("MT5 initialization failed. Check credentials.")
        return {}
    mt5.shutdown()
    results = {}
    for symbol in args.symbols:
        try:
            symbol_results = download_historical_data([symbol], years_back=args.years)
            if symbol in symbol_results:
                results.update(symbol_results)
                paths = symbol_results[symbol]
                m5_count = len(pd.read_csv(paths["m5"]))
                h1_count = len(pd.read_csv(paths["h1"]))
                print(f"  {symbol}: M5={m5_count:,} rows, H1={h1_count:,} rows")
        except RuntimeError as e:
            print(f"  {symbol}: ❌ Failed - {e}")
    return results


def run_clean(args):
    """Step 2: Clean raw data."""
    print("\n" + "=" * 60)
    print("STEP 2: CLEAN RAW DATA")
    print("=" * 60)
    results = clean_all_symbols(symbols=args.symbols)
    for key, count in results.items():
        print(f"  {key}: {count:,} rows")
    return results


def run_pipeline(args):
    """Step 3: Run feature pipeline."""
    print("\n" + "=" * 60)
    print("STEP 3: RUN FEATURE PIPELINE")
    print("=" * 60)
    results = prepare_backtest_data(symbols=args.symbols)
    return results


def run_backtest(args):
    """Step 4: Run backtest."""
    print("\n" + "=" * 60)
    print("STEP 4: RUN BACKTEST")
    print("=" * 60)
    metrics = run_full_backtest(symbols=args.symbols, initial_balance=args.initial_balance)
    return metrics


def load_live_data(symbol_name: str, lookback_days: int = 7):
    """Load recent M5 data from MT5 for live analysis."""
    try:
        symbol = resolve_symbol(symbol_name)
    except RuntimeError as e:
        logger.warning(f"Symbol resolve failed: {e}. Using raw name.")
        symbol = symbol_name
    end_utc = datetime.now(timezone.utc)
    start_utc = end_utc - timedelta(days=lookback_days)
    df = get_data_range(symbol, mt5.TIMEFRAME_M5, start_utc, end_utc)
    if "tick_volume" in df.columns and "volume" not in df.columns:
        df["volume"] = df["tick_volume"]
    return df.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)


def run_live(args):
    """Step 5: Live demo trading."""
    print("\n" + "=" * 60)
    print("STEP 5: LIVE DEMO TRADING")
    print("=" * 60)

    config = {sym: {"symbol": sym, "max_positions_per_symbol": 1,
                     "max_daily_trades": args.max_daily_trades,
                     "max_daily_drawdown_pct": 4.0, "risk_per_trade": 0.01}
              for sym in args.symbols}

    if not init_mt5(args):
        logger.critical("Failed to initialize MT5")
        return
    if not validate_demo_account():
        mt5.shutdown()
        return

    # Validate all tradable symbols without disconnecting before the live loop.
    bridges = {}
    for sym in args.symbols:
        bridge = DemoBridge(config[sym])
        if not bridge.initialize_and_validate():
            logger.critical(f"Failed to validate {sym} bridge")
            mt5.shutdown()
            return
        bridges[sym] = bridge

    print(f"All symbols validated. Entering live monitoring loop...")
    print(f"Polling every {args.poll_seconds}s | Execute: {args.execute}")
    print(f"Live profile: M5 closed candles | SMC_SETUP | min SMC score {args.smc_min_score} | "
          f"SL {args.sl_atr} ATR / TP {args.tp_atr} ATR | max {args.max_daily_trades} trades/day")
    if not args.execute:
        print("DRY RUN: orders will be previewed only. Add --execute for DEMO order placement.")
    print("Press Ctrl+C to stop.\n")

    last_processed = {}
    cycle = 0

    try:
        while True:
            for symbol_name in args.symbols:
                try:
                    cfg = config[symbol_name]
                    live_m5 = load_live_data(symbol_name, args.lookback_days)
                    logger.info(f"{symbol_name}: {len(live_m5)} candles loaded")
                    if live_m5.empty:
                        continue

                    h1_symbol = symbol_name
                    try:
                        h1_symbol = resolve_symbol(symbol_name)
                    except RuntimeError:
                        pass
                    end_utc = datetime.now(timezone.utc)
                    start_utc = end_utc - timedelta(days=args.lookback_days)
                    live_h1 = get_data_range(h1_symbol, mt5.TIMEFRAME_H1, start_utc, end_utc)
                    pipeline = run_full_pipeline(live_m5, live_h1)

                    latest = latest_closed_pipeline_row(pipeline)
                    candle_time = latest["time"]

                    if last_processed.get(symbol_name) is not None and candle_time <= last_processed[symbol_name]:
                        continue

                    if is_live_smc_signal(latest, args.smc_min_score):
                        print(f"\n{'='*50}")
                        print(f"{symbol_name} | {candle_time}")
                        print(f"Signal: {latest['signal']} | Bias: {latest['bias']} | "
                              f"SMC Score: {latest['smc_score']:.0f} | Setup: {latest.get('setup_type', 'N/A')}")
                        print(f"Market State: {latest['market_state']} | Trend: {latest['trend']}")
                        print(f"Pattern: {latest.get('bull_pattern_name') if latest['bias'] == 'BUY' else latest.get('bear_pattern_name')}")
                        print(f"Close: {latest['close']:.2f}")

                        signal_row = build_live_signal_row(latest, args.sl_atr, args.tp_atr)

                        bridge = DemoBridge(cfg)
                        bridge.initialize_and_validate()
                        result = bridge.execute_signal(signal_row, execute=args.execute)
                        if result.get("success"):
                            if result.get("preview"):
                                print(f"PREVIEW: {symbol_name} {latest['bias']} | "
                                      f"Lot: {result['lot']:.2f} | Price: {result['price']:.2f}")
                            else:
                                print(f"EXECUTED: {symbol_name} {latest['bias']} | Ticket: {result.get('ticket')}")
                        bridge.shutdown()
                        last_processed[symbol_name] = candle_time
                    else:
                        if cycle % 10 == 0:
                            print(f"  {symbol_name}: No SMC signal "
                                  f"(signal={latest.get('signal')}, smc_score={latest.get('smc_score', 0):.0f})")

                except Exception as e:
                    logger.error(f"Error processing {symbol_name}: {e}")

            cycle += 1
            if args.once:
                print("\nOne live scan cycle complete.")
                break
            print(f"\nSleeping {args.poll_seconds}s (cycle {cycle})...")
            time.sleep(args.poll_seconds)

    except KeyboardInterrupt:
        print("\n\nSystem stopped by user.")
    finally:
        mt5.shutdown()


def main():
    args = parse_args()

    if args.mode == "download":
        run_download(args)
    elif args.mode == "clean":
        run_clean(args)
    elif args.mode == "pipeline":
        run_pipeline(args)
    elif args.mode == "backtest":
        run_backtest(args)
    elif args.mode == "live":
        run_live(args)
    elif args.mode == "all":
        run_download(args)
        run_clean(args)
        run_pipeline(args)
        run_backtest(args)

    print("\nATS Pipeline Complete.")


if __name__ == "__main__":
    main()
