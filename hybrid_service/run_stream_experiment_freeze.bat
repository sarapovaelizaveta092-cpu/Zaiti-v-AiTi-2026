@echo off
rem Эксперимент С ЗАМОРОЗКОЙ окна (итоговое правило управляет заморозкой): оценки v6 через движок сервиса.
rem Результат: stream_experiment_freeze\pieces. Лог: stream_experiment_freeze\log_w*.txt
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set "PY="
python -c "import sys" >nul 2>nul && set "PY=python"
if not defined PY ( py -3 -c "import sys" >nul 2>nul && set "PY=py -3" )
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\anaconda3\python.exe" set "PY=%LOCALAPPDATA%\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY ( echo Python not found & pause & exit /b 1 )
%PY% -c "import numpy, pandas, scipy, yaml" || ( echo Installing packages... & %PY% -m pip install numpy pandas scipy pyyaml )
if not exist stream_experiment_freeze mkdir stream_experiment_freeze
set /a NW=%NUMBER_OF_PROCESSORS%-1
if %NW% GTR 6 set NW=6
if %NW% LSS 1 set NW=1
echo Workers: %NW%
set /a LAST=%NW%-1
for /L %%i in (0,1,%LAST%) do start "stream worker %%i" /min cmd /c "%PY% tools\stream_experiment_freeze.py %%i %NW% > stream_experiment_freeze\log_w%%i.txt 2>&1"
echo Started %NW% workers. Progress: stream_experiment_freeze\log_w*.txt, results: stream_experiment_freeze\pieces
echo Window can be closed; workers keep running.
timeout /t 15
