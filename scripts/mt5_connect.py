"""Direct MT5 connection with .env credentials."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()

login = int(os.getenv("MT5_LOGIN", "0"))
password = os.getenv("MT5_PASSWORD", "")
server = os.getenv("MT5_SERVER", "MetaQuotes-Demo")
path = os.getenv("MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")

print(f"Connecting: login={login}, server={server}")
print(f"Path: {path}")
print(f"Password length: {len(password)}")

import MetaTrader5 as mt5

# Try with all params
result = mt5.initialize(path=path, login=login, password=password, server=server)
print(f"Init: {result}, Error: {mt5.last_error()}")

if result:
    acc = mt5.account_info()
    print(f"Connected: {acc.login} | Balance: ${acc.balance:.2f} | Server: {acc.server}")

    # Test symbol access
    for sym in ["US30", "USTECH100"]:
        sel = mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        print(f"  {sym}: select={sel}, {info.name if info else 'NOT FOUND'}")

    mt5.shutdown()
else:
    print("\nTrying alternative - kill terminal and let API launch it...")
    import subprocess
    subprocess.run(["taskkill", "/f", "/im", "terminal64.exe"], capture_output=True)
    import time
    time.sleep(3)
    result = mt5.initialize(path=path, login=login, password=password, server=server)
    print(f"Init after restart: {result}, Error: {mt5.last_error()}")
    if result:
        acc = mt5.account_info()
        print(f"Connected: {acc.login if acc else 'N/A'}")
        mt5.shutdown()