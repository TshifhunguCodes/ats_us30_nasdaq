"""Launch MT5 with credentials, then connect Python to running instance."""
import sys, os, time, subprocess

# First ensure all terminals are dead
subprocess.run(["taskkill", "/f", "/im", "terminal64.exe"], capture_output=True)
time.sleep(2)

# Launch MT5 with login arguments
path = r"C:\Program Files\MetaTrader 5\terminal64.exe"
login = "5049705483"
password = "Tshifhungu12@"
server = "MetaQuotes-Demo"

print("Launching MT5 terminal...")
# Use cmd.exe to avoid PowerShell quoting issues
cmd = f'start "" "{path}" /login:{login} /password:{password} /server:{server} /auto'
result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print(f"Launch command sent. stdout={result.stdout}, stderr={result.stderr}")

# Wait for terminal to initialize and connect
print("Waiting 20 seconds for MT5 to connect...")
time.sleep(20)

# Now try to connect Python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import MetaTrader5 as mt5

print("Connecting Python to running MT5...")
result = mt5.initialize(path=path)
print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"Connected: {acc.login} | Balance: ${acc.balance:.2f}")
    for sym in ["US30", "USTECH100"]:
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        if info:
            tick = mt5.symbol_info_tick(sym)
            print(f"  {sym}: bid={tick.bid:.2f} ask={tick.ask:.2f}" if tick else f"  {sym}: available")
        else:
            # Try to find it
            all_syms = mt5.symbols_get()
            matches = [s.name for s in all_syms if "US30" in s.name.upper() or "TECH" in s.name.upper() or "100" in s.name]
            print(f"  Available related: {matches[:10]}")
    mt5.shutdown()
else:
    print(f"Checking processes...")
    r = subprocess.run(["tasklist", "/fi", "IMAGENAME eq terminal64.exe"], capture_output=True, text=True)
    print(r.stdout)