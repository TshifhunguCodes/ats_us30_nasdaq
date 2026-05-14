"""Fix MT5 connection once and for all."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Load .env from the project root
from dotenv import load_dotenv
dotenv_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(dotenv_path)
print(f"Loading .env from: {dotenv_path}")
print(f"File exists: {os.path.exists(dotenv_path)}")

login = int(os.getenv("MT5_LOGIN", "0"))
password = os.getenv("MT5_PASSWORD", "")
server = os.getenv("MT5_SERVER", "MetaQuotes-Demo")
path = os.getenv("MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")

print(f"Login: {login}")
print(f"Password: '{password}' (len={len(password)})")
print(f"Server: {server}")
print(f"Path: {path}")

# Kill any existing MT5 terminal first
print("\nKilling existing MT5 processes...")
os.system("taskkill /f /im terminal64.exe 2>nul")
time.sleep(3)

import MetaTrader5 as mt5
print("\nInitializing MT5 with credentials...")
result = mt5.initialize(path=path, login=login, password=password, server=server)
print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"\nConnected: {acc.login} | Balance: ${acc.balance:.2f} | Server: {acc.server}")
    print(f"Trade mode: {'DEMO' if acc.trade_mode == 1 else 'LIVE' if acc.trade_mode == 0 else str(acc.trade_mode)}")

    for sym in ["US30", "USTECH100"]:
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        if info:
            tick = mt5.symbol_info_tick(sym)
            print(f"  {sym}: {info.name} bid={tick.bid:.2f} ask={tick.ask:.2f}" if tick else f"  {sym}: {info.name}")
        else:
            print(f"  {sym}: NOT FOUND in market watch")
else:
    print(f"\nFailed. Last error details: {mt5.last_error()}")
    print("\nTrying with just path (no login) - maybe it auto-logs...")
    mt5.shutdown()
    time.sleep(2)
    result = mt5.initialize(path=path)
    print(f"Init without login: {result}, Error: {mt5.last_error()}")
    if result:
        acc = mt5.account_info()
        print(f"Account: {acc.login if acc else 'N/A'}")

mt5.shutdown()