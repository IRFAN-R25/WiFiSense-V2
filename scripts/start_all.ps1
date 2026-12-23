$ErrorActionPreference = "Stop"
$ScriptDir = $PSScriptRoot

Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$ScriptDir\start_backend.ps1`""
Start-Sleep -Seconds 3
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$ScriptDir\start_frontend.ps1`""

Write-Host "Launched backend (http://127.0.0.1:8000) and dashboard (http://127.0.0.1:8501) in separate windows."
