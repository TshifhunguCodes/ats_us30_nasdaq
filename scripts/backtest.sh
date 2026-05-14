#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
#  backtest.sh  —  Run offline backtest
#  Usage: ./scripts/backtest.sh us30_m5.csv SCALP
#         ./scripts/backtest.sh nas_h1.csv  SWING
# ═══════════════════════════════════════════════════════════════════
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

FILE=${1:-"data/exports/us30_m5.csv"}
MODE=${2:-"SCALP"}

cd "$PROJECT_DIR"
echo "Running backtest: $FILE [$MODE]"
python data/backtester.py --file "$FILE" --mode "$MODE"
