@echo off
REM Relanza (o retoma) el escenario de horarios. Salta lo ya terminado.
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python mitig_horario.py >> mitig_horario.log 2>&1
