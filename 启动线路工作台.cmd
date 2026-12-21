@echo off
cd /d "%~dp0"
echo http://127.0.0.1:8765/
call conda run --no-capture-output -n deqas python -m experiments.studio
pause
