#!/usr/bin/env python3
"""Download data, run pipeline, backtest - handles MT5 @ in password."""
import sys, os, time, subprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Read credentials
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

login = os.getenv("MT5_LOGIN", "0")
server = os.getenv("MT5_SERVER", "MetaQuotes-Demo")
path = r"C:\Program Files\MetaTrader 5\terminal64.exe"

print("=" * 50)
print("ATS US30 & NASDAQ - DATA DOWNLOAD + BACKTEST")
print("=" * 50)
print(f"Account: {login} @ {server}")

# Kill existing MT5
subprocess.run(["taskkill", "/f", "/im", "terminal64.exe"], capture_output=True)
time.sleep(2)

# Launch MT5 WITHOUT password - it will show login screen
# But the .env path matches saved config
print("Launching MT5 terminal...")
subprocess.Popen([path], shell=True)
print("Waiting 30s for MT5 to fully open and be ready...")
time.sleep(30)

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone, timedelta

print("\nConnecting Python to running MT5...")
for i in range(3):
    result = mt5.initialize(path=path)
    print(f"  Attempt {i+1}: Init: {result}, Error: {mt5.last_error()}")
    if result:
        break
    time.sleep(5)

if not result:
    print("\nPlease log in manually to MT5 (window should be open)")
    print(f"  Login: {login}")
    print(f"  Server: {server}")
    print("  Password: (your password)")
    print("\nThen press Enter here...")
    input()

result = mt5.initialize(path=path)
print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"\nConnected: {acc.login} | Balance: ${acc.balance:.2f}")
else:
    print("FATAL: Cannot connect to MT5. Please open MT5 manually and log in.")
    sys.exit(1)

# Check symbols
from broker.data_extractor import resolve_symbol, get_data_range_chunked, get_data_range
from pathlib import Path

resolved_symbols = {}
for sym_name in ["US30", "NAS100"]:
    try:
        resolved = resolve_symbol(sym_name)
        resolved_symbols[sym_name] = resolved
        print(f"  {sym_name} -> {resolved}")
    except RuntimeError as e:
        print(f"  {sym_name}: {e}")
        sys.exit(1)

# Download
output_dir = Path("data/historical")
output_dir.mkdir(parents=True, exist_ok=True)

end = datetime.now(timezone.utc)
start = end - timedelta(days=730)

for sym, resolved in resolved_symbols.items():
    print(f"\nDownloading {sym} ({resolved})...")
    
    print(f"  M5 (2 years, chunked)...")
    df_m5 = get_data_range_chunked(resolved, mt5.TIMEFRAME_M5, start, end, chunk_days=120)
    m5_path = output_dir / f"{sym}_m5_raw.csv"
    df_m5.to_csv(m5_path, index=False)
    print(f"  M5: {len(df_m5):,} rows")
    
    print(f"  H1 (2 years)...")
    df_h1 = get_data_range(resolved, mt5.TIMEFRAME_H1, start, end)
    h1_path = output_dir / f"{sym}_h1_raw.csv"
    df_h1.to_csv(h1_path, index=False)
    print(f"  H1: {len(df_h1):,} rows")

print("\n" + "=" * 50)
print("DOWNLOAD COMPLETE")
print("=" * 50)

# Clean
print("\nCleaning data...")
from data.cleaning_agent import clean_all_symbols
clean_all_symbols(symbols=["US30", "NAS100"])

# Pipeline
print("\nFeature pipeline...")
from features.pipeline_transforms import prepare_backtest_data
prepare_backtest_data(symbols=["US30", "NAS100"])

# Backtest
print("\nRunning backtest...")
from data.backtester_engine import run_full_backtest
initial = float(acc.balance) if result and hasattr(acc, 'balance') else 10000.0
run_full_backtest(symbols=["US30", "NAS100"], initial_balance=initial)

mt5.shutdown()
print("\nPipeline complete!")