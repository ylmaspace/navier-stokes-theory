# YLMA Navier-Stokes Research Engine — PowerShell console

## Interface

The product is a native console executable, not a GUI and not a terminal imitation.
It starts in PowerShell with a compact command prompt:

`PS YLMA>`

The process streams research events, candidate results, verification status,
checkpoints, elapsed time, and candidate throughput. Commands can be entered while
the research worker is running.

## Commands

| Command | Action |
|---|---|
| `NavierLab -init --max 12` | Start or resume a deterministic sweep |
| `NavierLab -init --max 12 --fresh` | Start a new sweep and ignore an older checkpoint |
| `run audit --n 16 --nu 0.01 --dt 0.00025 --final-time 0.002` | Run one audit and its deeper verification |
| `run quality` | Run Ruff, Pytest, and compile checks from source |
| `pause`, `resume`, `stop` | Control the active investigation |
| `status` | Show state, candidate count, elapsed time, and throughput |
| `reports` | List Markdown reports |
| `report dossier` | Generate the Millennium evidence dossier |
| `help`, `clear`, `exit` | Help, clear console, or exit safely |

## Checkpoint and recovery

The engine writes an atomic checkpoint after every completed candidate to
`reports/research/active_checkpoint.json`. A compatible unfinished run resumes
automatically when the same `--max` is used. Use `--fresh` to deliberately start
a separate run. A stop request is honoured after the current candidate has finished;
Ctrl+C requests the same safe stop. Completed candidate reports are retained.

The checkpoint is a progress-recovery mechanism, not a way to continue a partially
computed numerical time step. A candidate is restarted from its initial condition
if it had not completed when the process stopped.

## Staged research and automatic verification

The engine evaluates candidates sequentially from the finite 27-point experiment
matrix (resolution, viscosity, and time-step combinations). `--max` selects how
many of those configurations are included; it does not create an unbounded search.

1. **Screen:** run the eight-check numerical audit for the current candidate.
2. **Reject and continue:** if any screening check fails, record the result and move
   automatically to the next candidate.
3. **Escalate:** only a candidate passing every screening check is labelled
   `PROMISING` and sent to deeper verification.
4. **Deep verification:** seven checks are reported: the initial gate, fresh-run
   reproducibility, three-level temporal refinement, finite states at every time
   step, incompressibility throughout the trajectory, unforced kinetic-energy
   monotonicity, and the viscous-dissipation identity throughout.
5. **Record:** preserve the audit, verification JSON/Markdown, trajectory metrics,
   thresholds, operations, and overall status in the research dossier.

The verification uses the same solver implementation, not a second independent
solver. `NUMERICALLY_REPRODUCIBLE_LEAD` means only that this finite test battery
passed. It is not a theorem, a continuum error bound, or a proof of a Clay alternative.

## Scientific boundaries

The current numerical engine covers the periodic, unforced Taylor-Green baseline.
It does not implement forced alternatives C/D, rigorous continuum error bounds, or
a proof of any Clay alternative. Finite numerical tests can falsify a computation
or provide exploratory evidence; they cannot establish a theorem over all admissible
initial data. The Millennium dossier is explicitly NOT A PROOF and NOT READY TO SUBMIT.

## Windows build

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\build_desktop.ps1
.\dist\YLMA-NavierStokes-Engine.exe
```

The PyInstaller build uses `--console`, not `--windowed`, and does not install
or bundle PySide6.
