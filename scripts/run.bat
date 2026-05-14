@echo off
:: ═══════════════════════════════════════════════════════════════════
::  run.bat  —  Start the ATS on Windows
:: ═══════════════════════════════════════════════════════════════════

echo ==========================================
echo   US30 ^& NASDAQ ATS — Startup
echo ==========================================

SET PROJECT_DIR=%~dp0..

:: Check .env
IF NOT EXIST "%PROJECT_DIR%\.env" (
    echo [ERROR] .env file not found!
    echo   Run: copy .env.example .env
    echo   Then fill in your MT5 credentials.
    pause
    exit /b 1
)

:: Install dependencies
echo [INFO] Checking dependencies...
pip install -r "%PROJECT_DIR%\requirements.txt" -q

:: Run tests
echo [INFO] Running tests...
cd "%PROJECT_DIR%"
python -m pytest tests/ -q --tb=short
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Tests failed. Fix errors before going live.
    pause
    exit /b 1
)

echo [INFO] All tests passed.
echo [INFO] Starting ATS...
echo.

:: Start bot
python "%PROJECT_DIR%\main.py"
pause
