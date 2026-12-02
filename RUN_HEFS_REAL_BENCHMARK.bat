@echo off
setlocal
cd /d "%~dp0"
title HEFS - real data and simulated expert validation
set PYTHONPATH=
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
%PY% -m pip install ".[realdata,iefs]"
if errorlevel 1 goto fail
%PY% -m pip check
if errorlevel 1 goto fail
for /f %%i in ('%PY% -c "from datetime import datetime; print(datetime.now().strftime('%%Y%%m%%d_%%H%%M%%S_%%f'))"') do set "STAMP=%%i"
if not defined STAMP goto fail
if "%~1"=="" (
  %PY% -m hefs.real_benchmark --out "real_results_run_%STAMP%" --iefs
) else (
  %PY% -m hefs.real_benchmark --out "real_results_run_%STAMP%" --datasets digits_3_8 wisconsin lisbon_cp1000 --lisbon-csv "%~1" --iefs
)
if errorlevel 1 goto fail
echo PASS. Results: real_results_run_%STAMP%
pause
exit /b 0
:fail
echo Validation did not finish successfully. See console.
pause
exit /b 1
