@echo off
schtasks /end /tn "WebNetEmailReporter" >nul 2>&1
schtasks /delete /tn "WebNetEmailReporter" /f >nul 2>&1
echo WebNet standalone 30-minute email reporter task stopped and removed.
