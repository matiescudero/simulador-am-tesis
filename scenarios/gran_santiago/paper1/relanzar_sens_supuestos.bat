@echo off
REM Relanza (o retoma) la sensibilidad a transmitancia de copa y permanencias (protocolo_sens_supuestos.md).
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python sens_supuestos.py >> sens_supuestos.log 2>&1
