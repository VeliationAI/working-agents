@echo off
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
echo START %DATE% %TIME% > models\train_fast_console.log
"..\..\.venv\Scripts\python.exe" -u -m src.train_fast >> models\train_fast_console.log 2>&1
echo EXITCODE=%ERRORLEVEL% >> models\train_fast_console.log
