"""Quick connection - assumes MT5 is already running and logged in manually."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import MetaTrader5 as mt5

print("Attempting to connect to running MT5 terminal...")
result = mt5.initialize(path=r"C:\Program Files\MetaTrader 5\terminal64.exe")
print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"Connected: {acc.login} | Balance: ${acc.balance:.2f} | Server: {acc.server}")
    
    # Check available dataset
    from datetime import datetime, timezone, timedelta
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365*2)
    
    for sym in ["US30", "USTECH100"]:
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M5, start, end)
        if rates is not None:
            print(f"  {sym}: {len(rates)} M5 bars available")
        else:
            # Try to find the actual symbol
            all_s = mt5.symbols_get()
            matches = [s.name for s in all_s if "US30" in s.name.upper() or "TECH" in s.name.upper()]
            print(f"  {sym}: not found. Matches: {matches[:10]}")
    mt5.shutdown()
else:
    print("\nPlease manually:")
    print("  1) Open MetaTrader 5")
    print("  2) Log in to your demo account (5049705483)")
    print("  3) Make sure US30 and USTECH100 are in Market Watch")
    print("  4) Re-run this script")
    print("\nYour credentials:")
    print(f"  Login: 5049705483")
    print(f"  Server: MetaQuotes-Demo")
    print(f"  Password: Tshifhungu12@")