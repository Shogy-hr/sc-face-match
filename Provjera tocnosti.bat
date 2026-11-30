@echo off
cd /d "%~dp0"
echo Provjera tocnosti na glavama iz igre (10-20 minuta, ukljucuje fino podesavanje)...
echo.
.venv\Scripts\python -m scfacematch selftest --refine
echo.
echo Rezultat je spremljen u logs\selftest.txt
pause
