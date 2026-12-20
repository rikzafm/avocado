@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto problem
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto problem
)
".venv\Scripts\python.exe" launch.py
if errorlevel 1 goto problem
exit /b
:problem
echo Check Python 3.12 and the installation steps in README.md.
pause
