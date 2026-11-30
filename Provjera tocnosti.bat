@echo off
cd /d "%~dp0"
echo Provjera tocnosti na glavama iz igre (par minuta)...
echo.
.venv\Scripts\python -m scfacematch selftest
echo.
echo Rezultat je spremljen u logs\selftest.txt
pause
