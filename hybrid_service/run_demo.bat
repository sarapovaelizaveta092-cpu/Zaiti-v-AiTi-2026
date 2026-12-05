@echo off
chcp 65001 >nul
rem ===== Demo: SCADA simulator (OPC UA) + diagnostics service + HMI in the browser =====
cd /d "%~dp0"
python -m pip install -r requirements-service.txt || goto :error
start "SCADA simulator (OPC UA :4840)" cmd /k python simulator\scada_sim.py --unit "ГПА-1=data\КС-2.csv.gz" --unit "ГПА-2=data\норма_март_демо.csv.gz" --speed 0.2 --loop
timeout /t 6 >nul
start "Hybrid diagnostics service" cmd /k python -m service.app --config config\service.yaml
timeout /t 6 >nul
start "" http://127.0.0.1:8080/
echo.
echo Открыто: HMI http://127.0.0.1:8080/
echo Результаты по OPC UA: opc.tcp://localhost:4841/hybrid-diagnostics/  (смотреть в UaExpert)
echo Остановить: закройте два окна консоли.
goto :eof
:error
echo Не удалось установить зависимости. Нужен Python 3.10+ и доступ к pip.
exit /b 1
