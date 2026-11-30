@echo off
cd /d "%~dp0"
schtasks /run /tn "WebNetLiveTrainer" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    where pythonw.exe >nul 2>&1
    if %ERRORLEVEL% EQU 0 (
        start "" pythonw.exe "%~dp0run_forever.py"
    ) else (
        start "" python.exe "%~dp0run_forever.py"
    )
)
echo WebNet v2 full-time background service started on http://localhost:8000 (and http://127.0.0.1:8000)
