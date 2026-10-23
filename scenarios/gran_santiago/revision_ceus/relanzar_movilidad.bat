@echo off
REM CEUS revision P0.1 A/B: alternative mobility layers (routes, destinations). Resumable.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
C:\Users\mbell\anaconda3\envs\ox\python.exe rev_mobility.py Mroute >> rev_mobility.log 2>&1
C:\Users\mbell\anaconda3\envs\ox\python.exe rev_mobility.py Mdest >> rev_mobility.log 2>&1
