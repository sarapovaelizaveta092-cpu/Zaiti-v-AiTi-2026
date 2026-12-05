@echo off
rem Hybrid v6: continue after training (calibrate, evaluate, export). Log: train_log_resume.txt
cd /d "%~dp0"
set "LOG=%~dp0train_log_resume.txt"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set CUDA_VISIBLE_DEVICES=-1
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

set "D=--normal data\normal.csv.gz --ks1 data\ks1.csv.gz --ks2 data\ks2.csv.gz"
echo === calibrate + evaluate ===
echo [step] calibrate >> "%LOG%"
%PY% src\calibrate_and_eval_v6.py --output outputs_v6 %D% --resume-frozen >> "%LOG%" 2>&1 || goto :fail
echo [step] evaluate >> "%LOG%"
%PY% src\evaluate_v6.py --output outputs_v6 >> "%LOG%" 2>&1 || goto :fail
echo === export ===
echo [step] export >> "%LOG%"
%PY% src\export_v6.py --output outputs_v6 >> "%LOG%" 2>&1 || goto :fail

echo [done] %date% %time% >> "%LOG%"
echo.
echo DONE. Results: outputs_v6
pause
exit /b 0

:fail
echo [failed] %date% %time% >> "%LOG%"
echo.
echo A step failed. See train_log.txt
pause
exit /b 1
