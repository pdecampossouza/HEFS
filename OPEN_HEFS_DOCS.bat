@echo off
setlocal
cd /d "%~dp0"
if not exist "site\index.html" (
  echo Preview not found. Run BUILD_HEFS_DOCS.bat first.
  pause
  exit /b 1
)
start "" "%CD%\site\index.html"
