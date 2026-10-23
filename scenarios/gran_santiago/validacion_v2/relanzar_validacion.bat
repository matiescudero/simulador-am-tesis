@echo off
REM Relanza (o retoma) la validación temporal v2. Salta los meses ya terminados.
cd /d "%~dp0"
set NPROC=8
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python val2_run.py >> val2_run.log 2>&1
