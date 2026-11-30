@echo off
setlocal
cd /d "%~dp0"
echo === SC Face Match - instalacija ===
set PY=
for %%v in (3.12 3.11 3.13) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v
  )
)
if not defined PY (
  python -c "import sys" >nul 2>&1 && set PY=python
)
if not defined PY (
  echo Python nije pronaden. Instaliraj Python 3.12 s https://www.python.org/downloads/
  echo i oznaci "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Koristim: %PY%
if not exist .venv (
  %PY% -m venv .venv || goto :err
)
.venv\Scripts\python -m pip install --upgrade pip || goto :err
.venv\Scripts\python -m pip install -r requirements.txt || goto :err
echo.
echo Preuzimam StarBreaker...
.venv\Scripts\python -m scfacematch download-starbreaker
echo.
echo Gotovo! Pokreni start.bat
pause
exit /b 0
:err
echo Instalacija nije uspjela - posalji ovaj prozor.
pause
exit /b 1
