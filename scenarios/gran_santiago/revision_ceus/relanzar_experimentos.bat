@echo off
REM CEUS revision experiments E1 (segment static + hybrid), E3 (hot-day behaviour), E2 (exposure metrics), E4 (mobility). Resumable.
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python rev_run.py E1 >> rev_run.log 2>&1
python rev_run.py E3 >> rev_run.log 2>&1
python rev_run.py E2 >> rev_run.log 2>&1
python rev_run.py E4 >> rev_run.log 2>&1
