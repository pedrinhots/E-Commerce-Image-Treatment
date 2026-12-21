@echo off
REM E-Commerce Image Treatment (local AI only). Double-click to start on Windows.
title E-Commerce Image Treatment
cd /d "%~dp0"
if "%PORT%"=="" set PORT=7560
if not exist .venv\Scripts\python.exe (
  echo First run: creating the environment...
  python -m venv .venv || (echo Python not found. Install it from https://www.python.org/downloads/ and tick "Add Python to PATH". & pause & exit /b 1)
)
REM install dependencies only when requirements.txt changed
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>&1 || (
  echo Installing dependencies, this can take a few minutes...
  .venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
  copy /y requirements.txt .venv\installed-requirements.txt >nul
)
echo.
echo  ==============================================
echo    Open in your browser:  http://localhost:%PORT%
echo    To stop, close this window.
echo  ==============================================
echo.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 3; Start-Process 'http://localhost:%PORT%'"
.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port %PORT%
pause
