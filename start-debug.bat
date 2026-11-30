@echo off
rem Kao start.bat, ali s vidljivim prozorom za greske.
cd /d "%~dp0"
.venv\Scripts\python -m scfacematch app
pause
