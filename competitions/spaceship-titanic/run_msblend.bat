@echo off
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set SPACESHIP_FOLDS=5
set SPACESHIP_SEEDS=42,7,2024,3407,1337
set SPACESHIP_BLEND=all
set SPACESHIP_THREADS=4
echo START %DATE% %TIME% >> models\train_msblend_console.log
"..\..\.venv\Scripts\python.exe" -u -m src.train_msblend >> models\train_msblend_console.log 2>&1
echo EXITCODE=%ERRORLEVEL% >> models\train_msblend_console.log
