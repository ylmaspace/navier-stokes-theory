# YLMA Navier-Stokes Lab — Desktop Validation Center

## Purpose

The desktop application has two pages:

- **Lab:** dashboard, investigation controls, candidate table, progress, and an
  application-owned command console styled like a PowerShell terminal.
- **Reports:** Markdown report browser and a dedicated Millennium Prize evidence
  dossier.

The console is **not PowerShell** and does not execute arbitrary shell commands.
It accepts only the documented NavierLab command language.

## Commands

| Command | Action |
|---|---|
| help | Show available commands |
| NavierLab -init --max 12 | Start a deterministic parameter sweep |
| run all | Run source-tree quality gates, then the parameter sweep |
| run quality | Run Ruff, formatting, compilation, pytest, and Git whitespace checks |
| run audit --n 16 --nu 0.01 --dt 0.00025 --final-time 0.002 | Run one configured numerical audit |
| pause | Pause at the next candidate boundary |
| resume | Resume a paused sweep |
| stop | Stop after the current candidate returns |
| status | Display worker state |
| reports | Refresh the report index |
| report dossier | Generate the Millennium evidence dossier |
| clear | Clear the visible console |

The --max option is the number of deterministic parameter configurations to sample
(1..27), not a maximum resolution, proof strength, or optimization guarantee. Partial
sweeps are evenly distributed across the full 27-point grid over resolution, viscosity,
and time step; a one-candidate sweep uses the central configuration. Each completed
candidate is checkpointed to JSON and Markdown so interrupted runs retain their results.
When an initial audit passes, the app automatically starts a second-stage verification:
it repeats the same initial-value run from a fresh solver state, compares deterministic
state hashes, and performs candidate-specific temporal refinement at dt, dt/2, and dt/4.
A candidate is labelled NUMERICALLY_REPRODUCIBLE only if these finite checks pass.
This stage still uses the same solver implementation; it is not independent code
validation, a rigorous error bound, or a continuum proof. Pass/fail checks are gates,
not an optimization objective, so the app does not claim a unique or mathematically
optimal parameter combination.

In the frozen Windows executable, reports and experiment data are written to the
current user's LocalAppData directory under YLMA\NavierStokesLab. In a source checkout,
they are written under the repository root.

## Scientific boundaries

- Candidate ranking compares only the finite numerical checks actually run.
- A numerical PASS is not a proof of global regularity, uniqueness, or blow-up.
- The current solver does not implement forced alternatives C/D.
- A finite-grid growth event is not evidence of continuum blow-up.
- The Millennium dossier is an evidence index and review checklist. It is
  deliberately labelled NOT A PROOF and NOT READY TO SUBMIT AS A SOLUTION.
- The application does not automatically submit a claim to the Clay Mathematics
  Institute or promise prize eligibility or payment.

## Build on Windows

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    .\.venv\Scripts\python.exe -m pip install -e .
    .\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
    .\build_desktop.ps1

Output: dist\YLMA-NavierStokes-Lab.exe.

The executable is a one-file, windowed PyInstaller build. The Windows CI job builds
the executable and publishes it as the `YLMA-NavierStokes-Lab-Windows` workflow
artifact after lint, formatting, compilation, and test checks. Source-tree checks
(Ruff, pytest, and Git) are available when launched from a source checkout; the
frozen executable reports those checks as skipped because it is not a source
repository. Numerical experiments and report generation remain available.
