@echo off
setlocal
cd /d "%~dp0"
set "DFD_PYTHON=%USERPROFILE%\dfd-explain\DFD-FCG\.venv\Scripts\python.exe"
if not exist "%DFD_PYTHON%" set "DFD_PYTHON=python"
"%DFD_PYTHON%" scripts\start_demo.py --open-browser %*
if errorlevel 1 pause
