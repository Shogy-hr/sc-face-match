@echo off
setlocal
rem SC Face Match - azuriranje s GitHuba (bez gita).
rem Kopira se u TEMP i pokrece odande, jer ce prepisati i samog sebe.
if /i not "%~1"=="--run" (
  copy /y "%~f0" "%TEMP%\scfm-update.bat" >nul
  call "%TEMP%\scfm-update.bat" --run "%~dp0"
  exit /b
)
set "DEST=%~2"
if "%DEST:~-1%"=="\" set "DEST=%DEST:~0,-1%"
set "REPO=Shogy-hr/sc-face-match"
set "ZIP=%TEMP%\scfm-update.zip"
set "TMPD=%TEMP%\scfm-update"
echo === Azuriram SC Face Match s GitHuba ===
echo.
powershell -NoProfile -Command "try{$c=New-Object Net.Sockets.TcpClient;$c.Connect('127.0.0.1',7860);$c.Close();exit 1}catch{exit 0}"
if errorlevel 1 (
  echo Alat je upaljen - gasim ga da se ucita nova verzija...
  for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":7860 " ^| findstr LISTENING') do taskkill /PID %%P /F >nul 2>&1
  timeout /t 2 >nul
)
echo Preuzimam najnoviju verziju...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest 'https://github.com/%REPO%/archive/refs/heads/main.zip' -OutFile '%ZIP%' -UseBasicParsing; if(Test-Path '%TMPD%'){Remove-Item '%TMPD%' -Recurse -Force}; Expand-Archive '%ZIP%' '%TMPD%' -Force"
if errorlevel 1 goto :err
set "SRC="
for /d %%D in ("%TMPD%\*") do set "SRC=%%D"
if not defined SRC goto :err
echo Kopiram datoteke (postavke, knjiznica, likovi i StarBreaker ostaju)...
robocopy "%SRC%" "%DEST%" /E /XD .venv library output tools logs .git /XF config.json /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :err
if exist "%DEST%\.venv\Scripts\python.exe" (
  echo Provjeravam Python pakete...
  "%DEST%\.venv\Scripts\python.exe" -m pip install -q -r "%DEST%\requirements.txt"
) else (
  echo Okruzenje jos ne postoji - pokreni install.bat.
)
rd /s /q "%TMPD%" 2>nul
del "%ZIP%" 2>nul
echo.
echo Gotovo! Pokreni start.bat
pause
exit /b 0
:err
echo.
echo Azuriranje nije uspjelo - posalji screenshot ovog prozora.
pause
exit /b 1
