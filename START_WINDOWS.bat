@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -m venv .venv || python -m venv .venv || goto fail
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" launch_local.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup or startup failed. See README.md for manual setup.
pause
exit /b 1
