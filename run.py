"""Main Python entry point for Navier-Stokes Lab."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Keep console output readable on Windows terminals.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main() -> None:
    try:
        from navier_stokes.desktop import main as launch_lab
    except ModuleNotFoundError as exc:
        print(
            "[STARTUP ERROR] A required Python dependency is missing.",
            file=sys.stderr,
        )
        print(
            'Install the project with: .\\.venv\\Scripts\\python.exe -m pip install -e ".[dev]"',
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    launch_lab()


if __name__ == "__main__":
    main()