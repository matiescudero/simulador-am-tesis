@echo off
REM Revision round 2, R2.1 equal-resource canopy budget (resumable).
cd /d "%~dp0"
set NPROC=6
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python r2_budget.py >> r2_budget.log 2>&1
