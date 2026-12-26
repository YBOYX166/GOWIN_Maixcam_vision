@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
title OmniStereo PG200 - Live hardware
echo Live measured input only. Keep the terminal open. Ctrl+C releases UDP.
pwsh.exe -NoProfile -File verification\v19_verify\station.ps1
if errorlevel 1 (
  echo Verify the calibrated SRAM session and release UDP 52010.
  echo OmniStereo.cmd review is for the separate local development review.
  pause
  exit /b 1
)
endlocal
