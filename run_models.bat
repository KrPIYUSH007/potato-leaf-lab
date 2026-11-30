@echo off
cd /d "%~dp0"
if "%~1"=="" (
    ".venv\Scripts\python.exe" run_models.py --help
    if errorlevel 1 exit /b 1
    exit /b 0
)
".venv\Scripts\python.exe" run_models.py %*
exit /b %errorlevel%
