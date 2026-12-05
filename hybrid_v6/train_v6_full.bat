@echo off
rem Hybrid v6: install PyTorch (CPU) and run the full pipeline. Log: train_log.txt
cd /d "%~dp0"
set "LOG=%~dp0train_log.txt"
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

echo === 1/7 install PyTorch (CPU), may take several minutes ===
echo [step] pip torch >> "%LOG%"
%PY% -c "import torch" >nul 2>nul || %PY% -m pip install torch --index-url https://download.pytorch.org/whl/cpu >> "%LOG%" 2>&1
%PY% -c "import torch; print('torch', torch.__version__)" >> "%LOG%" 2>&1 || goto :fail

echo === 2/7 install other packages ===
echo [step] pip requirements >> "%LOG%"
%PY% -m pip install -r requirements.txt >> "%LOG%" 2>&1 || goto :fail

echo === 3/7 tests ===
echo [step] tests >> "%LOG%"
%PY% -m unittest discover -s tests -t . >> "%LOG%" 2>&1
echo [tests exit %errorlevel%] >> "%LOG%"

set "D=--normal data\normal.csv.gz --ks1 data\ks1.csv.gz --ks2 data\ks2.csv.gz"

echo === 4/7 drift report ===
echo [step] drift >> "%LOG%"
%PY% src\drift_v6.py %D% --output outputs_v6 >> "%LOG%" 2>&1 || goto :fail

echo === 5/7 TRAINING: about 1.5-2 hours, do not close this window ===
echo [step] train >> "%LOG%"
%PY% src\train_v6.py %D% --output outputs_v6 >> "%LOG%" 2>&1 || goto :fail

echo === 6/7 calibration and evaluation ===
echo [step] calibrate >> "%LOG%"
%PY% src\calibrate_and_eval_v6.py --output outputs_v6 %D% >> "%LOG%" 2>&1 || goto :fail
echo [step] evaluate >> "%LOG%"
%PY% src\evaluate_v6.py --output outputs_v6 >> "%LOG%" 2>&1 || goto :fail

echo === 7/7 export ===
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
