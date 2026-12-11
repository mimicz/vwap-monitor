@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtualenv not found: .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist ".env" (
    echo [ERROR] .env file not found. Please copy .env.example to .env first.
    pause
    exit /b 1
)

echo ==================================================================
echo  Fubon Neo 5m K + VWAP Intraday Monitor (Read-Only, No Orders)
echo  Reads today's watchlist.txt first, falls back to .env WATCHLIST
echo ==================================================================
echo.

".venv\Scripts\python.exe" fubon_vwap_monitor.py --watchlist-file watchlist.txt %*
set EXIT_CODE=%ERRORLEVEL%

echo.
if not "%EXIT_CODE%"=="0" (
    echo [EXIT] Process exited with error code: %EXIT_CODE%
    pause
) else if "%~1"=="" (
    echo [DONE] Process finished normally. Press any key to close...
    pause >nul
)

endlocal
exit /b %EXIT_CODE%
