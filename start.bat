@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Prvo pokreni install.bat
  pause
  exit /b 1
)
.venv\Scripts\python -m scfacematch app
pause
