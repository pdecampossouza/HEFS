@echo off
setlocal
cd /d "%~dp0"
title HEFS - multi-expert panel laboratory
set PYTHONPATH=
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m pip install ".[playground,iefs]"
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m streamlit run playground/panel_lab.py --server.address localhost
if errorlevel 1 goto fail
exit /b 0
:fail
echo Could not start HEFS. See console.
pause
exit /b 1
