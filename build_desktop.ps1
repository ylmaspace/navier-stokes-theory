$ErrorActionPreference = "Stop"
Write-Host "Desktop executable packaging has been retired." -ForegroundColor Yellow
Write-Host "This project now runs directly from Python." -ForegroundColor Cyan
& "$PSScriptRoot\setup_dev.ps1"
if ($LASTEXITCODE -ne 0) { throw "Development setup failed." }