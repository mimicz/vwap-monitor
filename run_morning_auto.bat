@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1

cd /d "%~dp0"

set IS_SCHEDULED=0
for %%A in (%*) do (
    if /I "%%~A"=="--scheduled" set IS_SCHEDULED=1
)

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtualenv not found: .venv\Scripts\python.exe
    if "%IS_SCHEDULED%"=="0" pause
    exit /b 1
)

if not exist ".env" (
    echo [ERROR] .env file not found. Please copy .env.example to .env first.
    if "%IS_SCHEDULED%"=="0" pause
    exit /b 1
)

echo ==================================================================
echo  TW Daytrade Auto Screener + 5m K / VWAP Monitor (Read-Only)
echo  09:15 Auto Screen -^> LINE Push -^> 09:20-13:25 Monitor
echo ==================================================================
echo.

".venv\Scripts\python.exe" fubon_vwap_monitor.py --auto-screen %*
set EXIT_CODE=%ERRORLEVEL%

echo.
if "%IS_SCHEDULED%"=="0" (
    if not "%EXIT_CODE%"=="0" (
        echo [EXIT] Process exited with error code: %EXIT_CODE%
        pause
    ) else if "%~1"=="" (
        echo [DONE] Process finished normally. Press any key to close...
        pause >nul
    )
)

endlocal
exit /b %EXIT_CODE%
