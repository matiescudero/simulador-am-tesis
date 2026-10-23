@echo off
REM Relanza (o retoma) las corridas de la descomposicion de la exposicion (paper 1, C1).
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python descomp_run.py >> descomp_run.log 2>&1
