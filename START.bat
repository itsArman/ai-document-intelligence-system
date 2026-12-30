@echo off
rem Easy setup + start: double-click this file.
rem Finds Python 3.12 (the OCR library needs exactly 3.12) and hands over
rem to run.py, which installs everything on first run and starts the tool.
cd /d "%~dp0"
title AI Document Intelligence - Easy Start

py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    py -3.12 run.py %*
    goto :done
)
python3.12 --version >nul 2>&1
if not errorlevel 1 (
    python3.12 run.py %*
    goto :done
)
python --version >nul 2>&1
if not errorlevel 1 (
    rem run.py re-execs under 3.12 if present, else prints install help.
    python run.py %*
    goto :done
)
echo Python pawa jay nai / Python not found.
echo Python 3.12 install koro / Install Python 3.12:
echo   winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
echo Tarpor START.bat abar double-click koro / Then double-click START.bat again.
pause
exit /b 1

:done
if errorlevel 1 (
    echo.
    echo Kichu ekta atkaiya geche / Something failed - uporer message poro.
    pause
)
