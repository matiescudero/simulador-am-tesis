@echo off
REM Relanza (o retoma) el recálculo de rutas con sus tramos. Salta los bloques terminados. Usa el entorno conda 'ox'.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
"C:\Users\mbell\anaconda3\envs\ox\python.exe" rutas_aristas.py >> rutas_aristas.log 2>&1
