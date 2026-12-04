@echo off
rem Start both dashboards: 8000 = top-down drone video, 8001 = PKLot oblique camera. Close the two windows to stop.
rem Default 127.0.0.1 (this PC only). For other devices: set HOST=<your LAN or Tailscale IP> before running (no auth: keep it private).
if "%HOST%"=="" set HOST=127.0.0.1
cd /d "%~dp0"
start "Dashboard 8000 (top-down video)" .venv\Scripts\python.exe web\app.py configs\p5587732.json --host %HOST% --port 8000 --loop
start "Dashboard 8001 (PKLot)" .venv\Scripts\python.exe web\app.py configs\pklot_pucpr.json --host %HOST% --port 8001 --loop
timeout /t 25 /nobreak >nul
start "" http://%HOST%:8000
start "" http://%HOST%:8001
