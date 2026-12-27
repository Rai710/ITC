@echo off
setlocal
cd /d "%~dp0"

where pythonw.exe >nul 2>nul
if errorlevel 1 (
    echo Python belum ditemukan. Jalankan DevAgent dari komputer yang sudah punya Python.
    pause
    exit /b 1
)

start "DevAgent" pythonw.exe -B "%~dp0desktop.py"
