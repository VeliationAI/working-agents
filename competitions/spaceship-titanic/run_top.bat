@echo off
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set SPACESHIP_FOLDS=5
set SPACESHIP_SEEDS=42,7,2024
set SPACESHIP_USE_MLP=0
echo START %DATE% %TIME% > models\train_top_console.log
"..\..\.venv\Scripts\python.exe" -u -m src.train_top >> models\train_top_console.log 2>&1
echo EXITCODE=%ERRORLEVEL% >> models\train_top_console.log
