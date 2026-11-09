@echo off
rem MOSS-Image LoRA training UI (local web page at http://127.0.0.1:7865/)
rem Usage: moss_ui.bat [--port N] [--no_browser]
rem Closing this window stops the UI only; a running training keeps going and is re-attached next time.
setlocal
set PYTHONUTF8=1
"%~dp0..\venv\Scripts\python.exe" "%~dp0moss_ui.py" %*
if errorlevel 1 pause
