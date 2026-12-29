@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
python -S -B -X utf8 capture_space.py osv8
python -B -X utf8 -u record.py collect
set "ERR=%ERRORLEVEL%"
echo.
pause
exit /b %ERR%
