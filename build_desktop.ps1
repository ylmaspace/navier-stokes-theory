$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"
if (!(Test-Path $Python)) {
    throw "Virtual environment not found. Create it with: py -3.12 -m venv .venv"
}

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $Python -m pip install -e ".[dev]"
if ($LASTEXITCODE -ne 0) { throw "Project installation failed" }
& $Python -m pip install -r requirements-desktop.txt
if ($LASTEXITCODE -ne 0) { throw "Engine dependencies installation failed" }

& $Python -m ruff format src tests scripts run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Ruff formatting failed" }
& $Python -m ruff format --check src tests scripts run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Ruff format verification failed" }
& $Python -m ruff check src tests scripts
if ($LASTEXITCODE -ne 0) { throw "Ruff checks failed" }
& $Python -m compileall -q src tests scripts run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Python compilation failed" }
& $Python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }

& $Python -m PyInstaller --noconfirm --clean --onefile --console --name YLMA-NavierStokes-Engine --paths src --collect-all numpy --collect-submodules navier_stokes run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Console executable build failed" }

Write-Host "Console engine created: dist\YLMA-NavierStokes-Engine.exe" -ForegroundColor Green
