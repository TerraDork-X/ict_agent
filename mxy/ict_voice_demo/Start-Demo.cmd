@echo off
cd /d "%~dp0"
"..\imvisible-env\Scripts\python.exe" "local_demo_server.py" --open
if errorlevel 1 pause
