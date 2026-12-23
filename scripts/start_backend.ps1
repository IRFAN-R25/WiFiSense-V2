$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Create it and install requirements.txt first."
}
if (-not (Test-Path (Join-Path $RepoRoot ".env"))) {
    Write-Warning ".env not found. Copy .env.example to .env and configure WIFISENSE_SECRET_KEY before running."
}

Write-Host "Starting WiFiSense V2 FastAPI backend on http://127.0.0.1:8000 ..."
& $VenvPython run.py serve-api --host 127.0.0.1 --port 8000
