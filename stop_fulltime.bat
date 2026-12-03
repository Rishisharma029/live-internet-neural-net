@echo off
cd /d "%~dp0"
python.exe "%~dp0email_reporter.py" --shutdown >nul 2>&1
schtasks /end /tn "WebNetLiveTrainer" >nul 2>&1
powershell -NoProfile -Command "foreach ($f in 'webnet.pid','webnet_server.pid') { if (Test-Path $f) { $p = Get-Content $f -ErrorAction SilentlyContinue; if ($p) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }; Remove-Item $f -Force -ErrorAction SilentlyContinue } }; Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Where-Object { $_.State -eq 'Listen' -and $_.OwningProcess -gt 0 } | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
echo WebNet v2 full-time background service stopped.
