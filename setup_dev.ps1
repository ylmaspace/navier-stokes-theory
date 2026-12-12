$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

if (!(Test-Path $Python)) {
    throw "Virtual environment not found. Create it with: py -3.12 -m venv .venv"
}

Write-Host "`n[1/6] Updating pip..." -ForegroundColor Cyan
& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

Write-Host "`n[2/6] Installing the project, development and science dependencies..." -ForegroundColor Cyan
& $Python -m pip install -e ".[dev,science]"
if ($LASTEXITCODE -ne 0) { throw "Project installation failed." }

Write-Host "`n[3/6] Checking Python syntax..." -ForegroundColor Cyan
& $Python -m compileall -q src tests scripts run.py
if ($LASTEXITCODE -ne 0) { throw "Python compilation failed." }

Write-Host "`n[4/6] Running Ruff..." -ForegroundColor Cyan
& $Python -m ruff check src tests scripts run.py
if ($LASTEXITCODE -ne 0) { throw "Ruff checks failed." }

Write-Host "`n[5/6] Running tests..." -ForegroundColor Cyan
& $Python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed." }

Write-Host "`n[6/6] Checking application startup imports..." -ForegroundColor Cyan
& $Python -c "import run; import navier_stokes.desktop; print('Startup imports: OK')"
if ($LASTEXITCODE -ne 0) { throw "Startup import check failed." }

Write-Host "`nVALIDATION COMPLETED." -ForegroundColor Green
Write-Host "Start the laboratory with: .\.venv\Scripts\python.exe .\run.py"