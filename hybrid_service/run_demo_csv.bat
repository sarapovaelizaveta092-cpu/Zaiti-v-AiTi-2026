@echo off
chcp 65001 >nul
rem ===== Demo without OPC UA: the service replays the CSV files itself =====
cd /d "%~dp0"
python -m pip install numpy pandas pyyaml || goto :error
start "Hybrid diagnostics service (CSV demo)" cmd /k python -m service.app --config config\demo_csv.yaml
timeout /t 5 >nul
start "" http://127.0.0.1:8080/
goto :eof
:error
exit /b 1
