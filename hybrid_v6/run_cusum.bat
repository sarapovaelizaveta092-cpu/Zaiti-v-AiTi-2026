@echo off
rem Hybrid v6: variant CUSUM. Log: log_cusum.txt
cd /d "%~dp0"
set "LOG=%~dp0log_cusum.txt"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
echo [start] %date% %time% > "%LOG%"

set "PY="
python -c "import sys" >nul 2>nul && set "PY=python"
if not defined PY ( py -3 -c "import sys" >nul 2>nul && set "PY=py -3" )
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\anaconda3\python.exe" set "PY=%LOCALAPPDATA%\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY (
  echo [error] Python not found >> "%LOG%"
  echo Python not found. Install Python 3.10+ from python.org and run again.
  pause
  exit /b 1
)
echo [python] %PY% >> "%LOG%"
%PY% --version >> "%LOG%" 2>&1

echo === CUSUM over the judge score (no PyTorch) ===
echo [step] cusum >> "%LOG%"
%PY% src\calibrate_cusum.py --output outputs_v6 >> "%LOG%" 2>&1 || goto :fail
%PY% tools\ablation_report.py >> "%LOG%" 2>&1
%PY% tools\plot_cusum.py >> "%LOG%" 2>&1
echo [done] %date% %time% >> "%LOG%"
echo.
echo DONE. Results: outputs_v6\cusum
pause
exit /b 0

:fail
echo [failed] %date% %time% >> "%LOG%"
echo.
echo A step failed. See log_cusum.txt
pause
exit /b 1
