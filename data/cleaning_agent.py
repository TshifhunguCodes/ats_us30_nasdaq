"""
Data cleaning agent — adapted for multi-symbol
"""
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def clean_file(path_in: Path, path_out: Path) -> int:
    """Clean a raw CSV: dedup, dropna, sort by time."""
    df = pd.read_csv(path_in, parse_dates=["time"])
    before = len(df)
    df = df.drop_duplicates(subset=["time"], keep="last")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.sort_values("time").reset_index(drop=True)
    df.to_csv(path_out, index=False)
    removed = before - len(df)
    logger.info(f"Cleaned {path_in.name}: {before} -> {len(df)} rows ({removed} removed)")
    return len(df)


def clean_all_symbols(raw_dir: str = "data/historical", clean_dir: str = "data/clean",
                      symbols: list = None):
    """Clean M5 and H1 data for all symbols."""
    raw_path = Path(raw_dir)
    clean_path = Path(clean_dir)
    clean_path.mkdir(parents=True, exist_ok=True)
    if symbols is None:
        symbols = ["US30", "NAS100"]
    results = {}
    for symbol in symbols:
        print(f"\nCleaning {symbol}...")
        raw_m5 = raw_path / f"{symbol}_m5_raw.csv"
        clean_m5 = clean_path / f"{symbol}_m5_clean.csv"
        if raw_m5.exists():
            rows = clean_file(raw_m5, clean_m5)
            results[f"{symbol}_m5"] = rows
        raw_h1 = raw_path / f"{symbol}_h1_raw.csv"
        clean_h1 = clean_path / f"{symbol}_h1_clean.csv"
        if raw_h1.exists():
            rows = clean_file(raw_h1, clean_h1)
            results[f"{symbol}_h1"] = rows
    return results