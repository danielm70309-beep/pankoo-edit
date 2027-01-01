@echo off
title Pankoo Edit Demo
cd /d "%~dp0"
set PANKOO_DEMO=1
if exist "runtime\ready.txt" if exist "ffmpeg\ffmpeg.exe" if exist "ffmpeg\ffprobe.exe" goto run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
if errorlevel 1 (
  pause
  exit /b 1
)
:run
start "" "runtime\Scripts\pythonw.exe" "%~dp0app.py"
