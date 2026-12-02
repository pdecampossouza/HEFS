@echo off
setlocal
cd /d "%~dp0"
title HEFS - independent local validation
set PYTHONPATH=
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
%PY% -m pip install --upgrade pip
if errorlevel 1 goto fail
%PY% -m pip install ".[validation,iefs]"
if errorlevel 1 goto fail
%PY% -m pip check
if errorlevel 1 goto fail
%PY% -c "import hefs,iefs; assert hefs.__version__=='0.1.0a3' and iefs.__version__=='0.3.0a2'; print(hefs.__file__); print(iefs.__file__)"
if errorlevel 1 goto fail
for /f %%i in ('%PY% -c "from datetime import datetime; print(datetime.now().strftime('%%Y%%m%%d_%%H%%M%%S_%%f'))"') do set "STAMP=%%i"
if not defined STAMP goto fail
set "OUT=results_run_%STAMP%"
mkdir "%OUT%"
%PY% -m pip freeze > "%OUT%\environment.txt"
%PY% -m unittest discover -s tests -v > "%OUT%\unit_tests.log" 2>&1
set "TEST_EXIT=%ERRORLEVEL%"
type "%OUT%\unit_tests.log"
if not "%TEST_EXIT%"=="0" goto fail
%PY% -m hefs.benchmark --out "%OUT%\benchmark" --n 220 --warmup 60 --seeds 42 0 1 > "%OUT%\benchmark.log" 2>&1
set "BENCH_EXIT=%ERRORLEVEL%"
type "%OUT%\benchmark.log"
if not "%BENCH_EXIT%"=="0" goto fail
%PY% -m hefs.panel_benchmark --out "%OUT%\panel_benchmark" --horizon 90 --warmup 60 --seeds 42 0 --scenarios immediate delayed competence_shift --iefs > "%OUT%\panel_benchmark.log" 2>&1
set "PANEL_EXIT=%ERRORLEVEL%"
type "%OUT%\panel_benchmark.log"
if not "%PANEL_EXIT%"=="0" goto fail
%PY% -m hefs.real_benchmark --out "%OUT%\real_benchmark" --datasets digits_3_8 wisconsin --scenarios reliable competence_shift --seeds 42 --iefs > "%OUT%\real_benchmark.log" 2>&1
set "REAL_EXIT=%ERRORLEVEL%"
type "%OUT%\real_benchmark.log"
if not "%REAL_EXIT%"=="0" goto fail
%PY% -m zipfile -c "HEFS_TEST_RESULTS_%STAMP%.zip" "%OUT%"
if errorlevel 1 goto fail
echo PASS. Send HEFS_TEST_RESULTS_%STAMP%.zip for review.
pause
exit /b 0
:fail
echo Validation did not finish successfully. See console or results_run logs.
pause
exit /b 1
