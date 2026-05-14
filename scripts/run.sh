#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
#  run.sh  —  Start the ATS on Linux / macOS
# ═══════════════════════════════════════════════════════════════════

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "  US30 & NASDAQ ATS — Startup"
echo "=========================================="

# Check .env exists
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "[ERROR] .env file not found!"
    echo "  Run: cp .env.example .env"
    echo "  Then fill in your MT5 credentials."
    exit 1
fi

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 not found."
    exit 1
fi

# Install dependencies if needed
echo "[INFO] Checking dependencies..."
pip install -r "$PROJECT_DIR/requirements.txt" -q

# Run tests first
echo "[INFO] Running tests..."
cd "$PROJECT_DIR"
python -m pytest tests/ -q --tb=short
if [ $? -ne 0 ]; then
    echo "[ERROR] Tests failed. Fix errors before going live."
    exit 1
fi

echo "[INFO] All tests passed."
echo "[INFO] Starting ATS..."
echo ""

# Start main bot
python "$PROJECT_DIR/main.py"
