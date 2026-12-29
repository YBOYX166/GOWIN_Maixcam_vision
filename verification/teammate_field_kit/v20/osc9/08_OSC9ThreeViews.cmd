@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
python -S -B -X utf8 ..\capture_space.py osc9
python -s -B -X utf8 -u capture_osc9.py collect
set "ERR=%ERRORLEVEL%"
echo.
pause
exit /b %ERR%
