@echo off
setlocal
cd /d "%~dp0"

findstr /R /B /C:"GMAIL_APP_PASSWORD=." /C:"SMTP_PASS=." ".env" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [WebNet Email Reporter] Missing GMAIL_APP_PASSWORD in "%~dp0.env".
    echo Create a Google App Password at https://myaccount.google.com/apppasswords
    echo and add this line to .env:
    echo     GMAIL_APP_PASSWORD=your_16_char_app_password
    exit /b 1
)

for /f "delims=" %%P in ('where pythonw.exe 2^>nul') do (
    set "PYW=%%P"
    goto :found_py
)
for /f "delims=" %%P in ('where python.exe 2^>nul') do (
    set "PYW=%%P"
    goto :found_py
)
echo [WebNet Email Reporter] Could not locate pythonw.exe or python.exe on PATH.
exit /b 1

:found_py
schtasks /create /f /tn "WebNetEmailReporter" /sc minute /mo 5 /tr "\"%PYW%\" \"%~dp0email_reporter.py\" --tick"
if %ERRORLEVEL% NEQ 0 (
    echo [WebNet Email Reporter] Failed to register Windows Task Scheduler job.
    exit /b 1
)
powershell -NoProfile -Command "$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -WakeToRun:$false -ExecutionTimeLimit (New-TimeSpan -Minutes 5); $task = Get-ScheduledTask -TaskName 'WebNetEmailReporter'; $t0 = $task.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskTimeTrigger' } | Select-Object -First 1; $t2 = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME; if ($t0) { Set-ScheduledTask -TaskName 'WebNetEmailReporter' -Trigger @($t0, $t2) -Settings $s | Out-Null }" >nul 2>&1
echo [WebNet Email Reporter] Scheduled Windows task "WebNetEmailReporter" every 5 minutes + on logon (--tick heartbeat + 30-min email).
python.exe "%~dp0email_reporter.py" --tick
exit /b %ERRORLEVEL%
