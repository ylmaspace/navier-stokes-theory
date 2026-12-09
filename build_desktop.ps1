$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"
if (!(Test-Path $Python)) {
    throw "Virtual environment not found. Create it with: py -3.12 -m venv .venv"
}

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

& $Python -m pip install -e .
if ($LASTEXITCODE -ne 0) { throw "Project installation failed" }

& $Python -m pip install -r requirements-desktop.txt
if ($LASTEXITCODE -ne 0) { throw "Desktop dependencies installation failed" }

& $Python -m ruff format src tests run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Ruff formatting failed" }
& $Python -m ruff format --check src tests run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Ruff formatting verification failed" }
& $Python -m ruff check src tests
if ($LASTEXITCODE -ne 0) { throw "Ruff checks failed" }
& $Python -m compileall -q src tests run_desktop.py
if ($LASTEXITCODE -ne 0) { throw "Python compilation failed" }
& $Python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }

$PyInstallerArgs = @(
    "--noconfirm", "--clean", "--onefile", "--windowed",
    "--name", "YLMA-NavierStokes-Lab",
    "--paths", "src",
    "--collect-all", "PySide6",
    "--collect-all", "numpy",
    "--collect-submodules", "navier_stokes",
    "run_desktop.py"
)
& $Python -m PyInstaller @PyInstallerArgs
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

Write-Host "Executable created: dist\YLMA-NavierStokes-Lab.exe" -ForegroundColor Green
