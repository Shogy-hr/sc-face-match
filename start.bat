@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\pythonw.exe (
  echo Prvo pokreni install.bat
  pause
  exit /b 1
)
start "" .venv\Scripts\pythonw.exe -m scfacematch app --auto-exit
