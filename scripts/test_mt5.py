import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import MetaTrader5 as mt5

print("MT5 Version:", mt5.__version__)

# Try various init methods
print("\n--- Attempt 1: initialize() without args ---")
result = mt5.initialize()
print(f"Init: {result}, Error: {mt5.last_error()}")

if not result:
    print("\n--- Attempt 2: initialize(path=...) ---")
    result = mt5.initialize(path=r"C:\Program Files\MetaTrader 5\terminal64.exe")
    print(f"Init: {result}, Error: {mt5.last_error()}")

if not result:
    print("\n--- Attempt 3: wait and retry ---")
    time.sleep(5)
    result = mt5.initialize(path=r"C:\Program Files\MetaTrader 5\terminal64.exe")
    print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"\nAccount: {acc.login if acc else 'N/A'}")
    print(f"Balance: ${acc.balance if acc else 0:.2f}")
    
    # Check symbols
    print("\nChecking symbols...")
    for sym in ["US30", "USTECH100"]:
        if mt5.symbol_select(sym, True):
            tick = mt5.symbol_info_tick(sym)
            print(f"  {sym}: bid={tick.bid:.2f} ask={tick.ask:.2f}" if tick else f"  {sym}: no tick")
        else:
            print(f"  {sym}: not available")
else:
    # Check process
    import subprocess
    r = subprocess.run(["tasklist", "/fi", "IMAGENAME eq terminal64.exe"], capture_output=True, text=True)
    print(f"\nRunning processes:\n{r.stdout}")

mt5.shutdown()