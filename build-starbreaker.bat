@echo off
setlocal
cd /d "%~dp0"
echo === Gradim StarBreaker iz najnovijeg koda (treba Rust) ===
where cargo >nul 2>&1
if errorlevel 1 (
  echo Rust nije instaliran. Instaliram Rust i Visual Studio C++ Build Tools...
  echo To traje 10-30 min i treba ~5 GB.
  winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" --accept-package-agreements --accept-source-agreements
  winget install -e --id Rustlang.Rustup --accept-package-agreements --accept-source-agreements
  "%USERPROFILE%\.cargo\bin\rustup" default stable
  set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)
where git >nul 2>&1
if errorlevel 1 winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
set "PATH=%USERPROFILE%\.cargo\bin;%ProgramFiles%\Git\cmd;%PATH%"
if not exist tools mkdir tools
if exist tools\StarBreaker-src (
  git -C tools\StarBreaker-src pull || goto :err
) else (
  git clone --depth 1 https://github.com/diogotr7/StarBreaker.git tools\StarBreaker-src || goto :err
)
cargo build --release --package starbreaker --manifest-path tools\StarBreaker-src\Cargo.toml || goto :err
if not exist tools\starbreaker mkdir tools\starbreaker
copy /y tools\StarBreaker-src\target\release\starbreaker.exe tools\starbreaker\starbreaker.exe >nul || goto :err
echo.
echo Gotovo! StarBreaker je u tools\starbreaker. Pokreni start.bat
pause
exit /b 0
:err
echo Gradnja nije uspjela - posalji ovaj prozor.
pause
exit /b 1
