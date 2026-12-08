@echo off
title Shoot or Wait? - AIDM gruppo 12
rem Avvia lo strumento interattivo (blocco C): doppio clic su questo file o su un suo collegamento.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Non trovo l'ambiente .venv nella cartella aidm-basket.
  pause
  exit /b 1
)
echo Avvio dell'app: il browser si apre da solo tra qualche secondo.
echo Per chiudere l'app basta chiudere questa finestra.
echo.
".venv\Scripts\python.exe" src\tool_app.py
pause
