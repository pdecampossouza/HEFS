@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-docs\Scripts\python.exe" (
  py -3.12 -m venv .venv-docs
  if errorlevel 1 goto failed
)
set "PY=.venv-docs\Scripts\python.exe"
"%PY%" -m pip install -r requirements-docs.txt
if errorlevel 1 goto failed
"%PY%" tools\build_docs.py
if errorlevel 1 goto failed
"%PY%" tools\check_docs.py
if errorlevel 1 goto failed
start "" "%CD%\site\index.html"
echo Documentation built and checked.
pause
exit /b 0
:failed
echo Build failed. Review the error above.
pause
exit /b 1
