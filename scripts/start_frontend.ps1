$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Create it and install requirements.txt first."
}

Write-Host "Starting WiFiSense V2 Streamlit dashboard on http://127.0.0.1:8501 ..."
& $VenvPython run.py serve-dashboard --host 127.0.0.1 --port 8501
