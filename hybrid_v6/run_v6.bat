@echo off
chcp 65001 >nul
rem ===== Hybrid v6: full pipeline on Windows. Paths point to the CSV converted in hybrid_service\data. =====
set NORMAL=%~dp0..\hybrid_service\data\normal.csv.gz
set KS1=%~dp0..\hybrid_service\data\КС-1.csv.gz
set KS2=%~dp0..\hybrid_service\data\КС-2.csv.gz
set OUT=outputs_v6

cd /d "%~dp0"
python -m unittest discover -s tests -t . || goto :error
python src\drift_v6.py --normal "%NORMAL%" --ks1 "%KS1%" --ks2 "%KS2%" --output %OUT% || goto :error
python src\train_v6.py --normal "%NORMAL%" --ks1 "%KS1%" --ks2 "%KS2%" --output %OUT% || goto :error
python src\calibrate_and_eval_v6.py --output %OUT% --normal "%NORMAL%" --ks1 "%KS1%" --ks2 "%KS2%" || goto :error
python src\evaluate_v6.py --output %OUT% || goto :error
python src\export_v6.py --output %OUT% || goto :error
echo.
echo Готово. Результаты: %OUT%\Результаты_Hybrid_v6.xlsx и %OUT%\Отчет_Hybrid_v6.md
goto :eof

:error
echo.
echo Шаг завершился с ошибкой. Если train прервался, просто запустите этот файл снова:
echo завершённые фолды и эпохи продолжатся с контрольных точек.
exit /b 1
