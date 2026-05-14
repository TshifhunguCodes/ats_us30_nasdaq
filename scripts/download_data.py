#!/usr/bin/env python3
"""Download 2 years of US30 + NAS100 data."""
import sys, os, time, subprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Read credentials from .env
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

login = os.getenv("MT5_LOGIN", "5049705483")
password = os.getenv("MT5_PASSWORD", "")
server = os.getenv("MT5_SERVER", "MetaQuotes-Demo")
path = r"C:\Program Files\MetaTrader 5\terminal64.exe"

print("=" * 50)
print("ATS DATA DOWNLOADER")
print("=" * 50)
print(f"Account: {login} @ {server}")

# Kill existing MT5 processes
subprocess.run(["taskkill", "/f", "/im", "terminal64.exe"], capture_output=True)
time.sleep(2)

# Launch MT5 using cmd.exe to handle the @ character properly
cmd = f'start "" "{path}" /login:{login} /password:{password} /server:{server} /auto'
print(f"Launching MT5 terminal...")
subprocess.run(cmd, shell=True)

# Wait for terminal to fully start and connect
print("Waiting 30s for MT5 to connect...")
time.sleep(30)

# Now connect MetaTrader5
import MetaTrader5 as mt5
import pandas as pd

print(f"Connecting Python to running MT5...")
result = mt5.initialize(path=path)
print(f"Init: {result}, Error: {mt5.last_error()}")

if not result:
    print("Trying with explicit credentials...")
    result = mt5.initialize(path=path, login=int(login), password=password, server=server)
    print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"Connected: {acc.login} | Balance: ${acc.balance:.2f}")
    
    # Check symbols
    for sym in ["US30", "USTECH100"]:
        sel = mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        if info:
            print(f"  {sym}: {info.name} - FOUND")
        else:
            # Search
            all_s = mt5.symbols_get()
            matches = [s.name for s in all_s if sym[:3].upper() in s.name.upper() or "100" in s.name.upper()]
            print(f"  {sym}: NOT FOUND. Related: {matches[:8]}")
    
    # Download data
    from datetime import datetime, timezone, timedelta
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=730)
    
    from broker.data_extractor import get_data_range_chunked, get_data_range
    from pathlib import Path
    
    output_dir = Path("data/historical")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for sym, resolved_name in [("US30", "US30"), ("NAS100", "USTECH100")]:
        print(f"\nDownloading {sym} ({resolved_name})...")
        
        # M5
        print(f"  M5 data (2 years, chunked)...")
        df_m5 = get_data_range_chunked(resolved_name, mt5.TIMEFRAME_M5, start, end, chunk_days=120)
        m5_path = output_dir / f"{sym}_m5_raw.csv"
        df_m5.to_csv(m5_path, index=False)
        print(f"  M5: {len(df_m5):,} rows -> {m5_path}")
        
        # H1
        print(f"  H1 data (2 years)...")
        df_h1 = get_data_range(resolved_name, mt5.TIMEFRAME_H1, start, end)
        h1_path = output_dir / f"{sym}_h1_raw.csv"
        df_h1.to_csv(h1_path, index=False)
        print(f"  H1: {len(df_h1):,} rows -> {h1_path}")
    
    print(f"\nDownload complete! Data saved to data/historical/")
    
    # Now run clean + pipeline + backtest
    print(f"\nStep 2: Cleaning data...")
    from data.cleaning_agent import clean_all_symbols
    clean_all_symbols(symbols=["US30", "NAS100"])
    
    print(f"\nStep 3: Feature pipeline...")
    from features.pipeline_transforms import prepare_backtest_data
    prepare_backtest_data(symbols=["US30", "NAS100"])
    
    print(f"\nStep 4: Running backtest...")
    from data.backtester_engine import run_full_backtest
    run_full_backtest(symbols=["US30", "NAS100"], initial_balance=7306.88)
    
    mt5.shutdown()
else:
    print(f"\nFAILED to connect to MT5.")
    print(f"Please manually:")
    print(f"  1) Open MetaTrader 5")
    print(f"  2) Log in: {login} / {server}")
    print(f"  3) Re-run this script")