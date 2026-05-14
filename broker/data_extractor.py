"""
MT5 Data Extraction for ATS_US30_NAS
Multi-symbol support (US30 + NAS100)
"""
import pandas as pd
import MetaTrader5 as mt5
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
import logging
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Load MT5 credentials from .env
_MT5_LOGIN = int(os.getenv("MT5_LOGIN", "0"))
_MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
_MT5_SERVER = os.getenv("MT5_SERVER", "MetaQuotes-Demo")
_MT5_PATH = os.getenv("MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")

# Symbol resolution maps
SYMBOL_MAP = {
    "US30": {
        "preferred": "US30",
        "variants": ["US30", "US30Cash", "DJ30", "WS30", "US30m", "US30.a",
                     "US30.b", "US30.c", "DowJones", "DJI", "US30-index",
                     "USA30", "US30Cashm", "DJ30Cash"]
    },
    "NAS100": {
        "preferred": "USTECH100",
        "variants": ["USTECH100", "USTECH100M", "ND100m", "NAS100", "NAS100Cash",
                     "US100", "NAS100m", "NAS100.a", "NAS100.b", "NAS100.c",
                     "Nasdaq", "NS100", "US100Cash", "NAS100-index",
                     "NAS100Cashm", "NASDAQ100", "NDX"]
    },
}


def resolve_symbol(symbol_name: str) -> str:
    """Resolve a symbol name to a tradable MT5 symbol with fallback variants."""
    if not mt5.initialize():
        raise RuntimeError("Failed to initialize MT5 for symbol resolution")

    mapping = SYMBOL_MAP.get(symbol_name, {"preferred": symbol_name, "variants": [symbol_name]})
    candidates = [mapping["preferred"]] + list(mapping["variants"])

    all_symbols = mt5.symbols_get() or []
    for sym in all_symbols:
        name = sym.name
        for key in [symbol_name, mapping["preferred"]]:
            if key.upper() in name.upper() or name.upper() in key.upper():
                if name not in candidates:
                    candidates.append(name)

    logger.info(f"Resolving {symbol_name}. Candidates: {candidates[:10]}...")

    for attempt in range(1, 4):
        for candidate in candidates:
            try:
                if mt5.symbol_select(candidate, True):
                    test_data = mt5.copy_rates_from_pos(candidate, mt5.TIMEFRAME_M5, 0, 1)
                    if test_data is not None and len(test_data) > 0:
                        logger.info(f"Resolved {symbol_name} -> {candidate}")
                        return candidate
            except Exception:
                continue
        if attempt < 3:
            logger.warning(f"Attempt {attempt}/3 failed. Retrying in 2s...")
            time.sleep(2)

    raise RuntimeError(f"Could not resolve any symbol for {symbol_name}")


def get_data_range(symbol: str, timeframe: int, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
    """Download OHLCV data from MT5 for a date range."""
    rates = mt5.copy_rates_range(symbol, timeframe, start_utc, end_utc)
    if rates is None:
        error = mt5.last_error()
        if error[0] == -2:  # Invalid params - likely no historical data
            logger.warning(f"No historical data available for {symbol} in MT5 demo account. "
                          f"Live trading will work but backtesting requires real account or different broker.")
            raise RuntimeError(f"No historical data available for {symbol} in this MT5 account")
        raise RuntimeError(f"MT5 returned no data for {symbol} tf={timeframe}: {error}")
    if len(rates) == 0:
        raise RuntimeError(f"MT5 returned empty dataset for {symbol}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def get_data_range_chunked(symbol: str, timeframe: int, start_utc: datetime,
                           end_utc: datetime, chunk_days: int = 120) -> pd.DataFrame:
    """Download large date ranges in chunks to avoid MT5 memory limits."""
    chunks = []
    current_start = start_utc
    while current_start < end_utc:
        current_end = min(current_start + timedelta(days=chunk_days), end_utc)
        chunk = get_data_range(symbol, timeframe, current_start, current_end)
        chunks.append(chunk)
        current_start = current_end
    return (pd.concat(chunks, ignore_index=True)
            .drop_duplicates(subset=["time"], keep="last")
            .sort_values("time")
            .reset_index(drop=True))


def _ensure_mt5():
    """Initialize MT5 with credentials from .env."""
    if mt5.terminal_info() is not None:
        return True
    if _MT5_LOGIN and _MT5_PASSWORD:
        return mt5.initialize(path=_MT5_PATH, login=_MT5_LOGIN,
                              password=_MT5_PASSWORD, server=_MT5_SERVER)
    return mt5.initialize(path=_MT5_PATH)


def download_historical_data(symbols: list, years_back: float = 2.0,
                             output_dir: str = "data/historical") -> dict:
    """Download M5 and H1 data for multiple symbols."""
    if not _ensure_mt5():
        err = mt5.last_error()
        raise RuntimeError(f"MT5 initialization failed: {err}")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    end_utc = datetime.now(timezone.utc)
    start_utc = end_utc - timedelta(days=int(years_back * 365))
    results = {}
    try:
        for symbol_name in symbols:
            print(f"\n{'='*50}")
            print(f"Downloading {symbol_name} data...")
            try:
                resolved = resolve_symbol(symbol_name)
                print(f"  M5 data ({years_back} years, chunked)...")
                df_m5 = get_data_range_chunked(resolved, mt5.TIMEFRAME_M5, start_utc, end_utc, chunk_days=120)
                m5_path = output_path / f"{symbol_name}_m5_raw.csv"
                df_m5.to_csv(m5_path, index=False)
                print(f"  M5: {len(df_m5):,} rows -> {m5_path}")
                print(f"  H1 data ({years_back} years)...")
                df_h1 = get_data_range(resolved, mt5.TIMEFRAME_H1, start_utc, end_utc)
                h1_path = output_path / f"{symbol_name}_h1_raw.csv"
                df_h1.to_csv(h1_path, index=False)
                print(f"  H1: {len(df_h1):,} rows -> {h1_path}")
                results[symbol_name] = {"m5": m5_path, "h1": h1_path, "resolved": resolved}
            except RuntimeError as e:
                error_msg = str(e)
                if "No historical data available" in error_msg or "empty dataset" in error_msg:
                    logger.warning(f"Skipping {symbol_name}: {e}")
                    print(f"  ⚠️  {symbol_name}: No historical data in MT5 demo account")
                    print(f"         Live trading will work, backtesting requires real account")
                else:
                    logger.error(f"Failed to download {symbol_name}: {e}")
                    print(f"  ❌ {symbol_name}: Failed - {e}")
    finally:
        mt5.shutdown()
    return results