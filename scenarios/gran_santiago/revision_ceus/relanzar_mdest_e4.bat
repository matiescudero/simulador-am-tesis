@echo off
REM CEUS revision: stochastic-destination mobility layer, then E4 (resumable).
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
C:\Users\mbell\anaconda3\envs\ox\python.exe rev_mobility.py Mdest >> rev_mobility.log 2>&1
python rev_run.py E4 >> rev_run.log 2>&1
