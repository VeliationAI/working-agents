@echo off
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set CUDA_VISIBLE_DEVICES=
set OMP_NUM_THREADS=4
"%~dp0..\..\.venv\Scripts\python.exe" -u -m src.train_fast > models\train_fast_console.log 2>&1
echo EXITCODE=%ERRORLEVEL% >> models\train_fast_console.log
