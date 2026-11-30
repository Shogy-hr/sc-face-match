@echo off
cd /d "%~dp0"
git pull || (echo git pull nije uspio & pause & exit /b 1)
.venv\Scripts\python -m pip install -r requirements.txt
echo Azurirano.
pause
