@echo off
REM Relanza (o retoma) la evaluación del escenario de arbolado. Salta lo ya terminado.
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python arb_evaluacion.py >> arb_evaluacion.log 2>&1
