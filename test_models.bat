@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run_models.py verify %*
exit /b %errorlevel%
