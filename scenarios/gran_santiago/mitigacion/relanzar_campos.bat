@echo off
REM Relanza (o retoma) la sensibilidad de arbolado a campos de calor alternativos (protocolo_campos_calor.md).
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python arb_campos.py >> arb_campos.log 2>&1
