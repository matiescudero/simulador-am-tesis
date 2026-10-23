@echo off
REM Relanza (o retoma) las corridas de entrenamiento del escenario de arbolado.
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python arb_entrenamiento.py >> arb_entrenamiento.log 2>&1
