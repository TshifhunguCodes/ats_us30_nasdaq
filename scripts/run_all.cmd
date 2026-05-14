@echo off
title ATS US30 & NASDAQ Pipeline
cd /d "%~dp0.."
echo ==================================================
echo ATS US30 and NASDAQ - Data Download + Backtest
echo ==================================================
echo.
echo Killing existing MT5...
taskkill /f /im terminal64.exe 2>nul
timeout /t 3 /nobreak >nul
echo.
echo Launching MT5 with account credentials...
start "" "C:\Program Files\MetaTrader 5\terminal64.exe" /login:5049705483 /password:Tshifhungu12@ /server:MetaQuotes-Demo /auto
echo Waiting 35 seconds for MT5 to connect...
timeout /t 35 /nobreak >nul
echo.
echo Running Python pipeline...
python scripts\download_and_backtest.py
echo.
echo Done! Check data/historical/, data/clean/, data/pipeline/, data/backtest/ for results.
pause