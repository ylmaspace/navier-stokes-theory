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
| `NavierLab -init --max 500` | Start or resume any positive finite experiment budget |
| `NavierLab -init --max 500 --fresh` | Start a new run and ignore an older checkpoint |
| `NavierLab -init --until-stop` | Keep generating candidates until `stop` or Ctrl+C |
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
automatically when the same finite budget or `--until-stop` mode is used. Use
`--fresh` to deliberately start a separate run. A stop request is honoured after the current candidate has finished;
Ctrl+C requests the same safe stop. Completed candidate reports are retained.

The checkpoint is a progress-recovery mechanism, not a way to continue a partially
computed numerical time step. A candidate is restarted from its initial condition
if it had not completed when the process stopped.

## Staged research and automatic verification

The engine evaluates candidates sequentially from a deterministic Halton low-discrepancy
sequence. Resolution and time step are selected from documented practical sets; viscosity
is sampled logarithmically over a continuous range. The stream is reproducible and is no
longer capped at 27 combinations. `--max N` sets any positive finite experiment budget;
`--until-stop` keeps generating candidates until `stop` or Ctrl+C. This is an expandable
numerical parameter search, not an infinite source of mathematical conjectures. Resource
limits, numerical stability, and the usefulness of the chosen parameter domain still matter.

1. **Screen:** run the eight-check numerical audit for the current candidate.
2. **Reject and continue:** if any screening check fails, record the result and move
   automatically to the next candidate.
3. **Escalate:** only a candidate passing every screening check is labelled
   `PROMISING` and sent to deeper verification.
4. **Deep verification:** nine checks are reported: the initial gate, spectral
   reproducibility, three-level temporal refinement, finite spectral states,
   spectral incompressibility, unforced energy monotonicity, the viscous-dissipation
   identity, an independent finite-difference shear-mode benchmark, and an
   independent finite-difference Taylor-Green trajectory.
5. **Record:** preserve the audit, verification JSON/Markdown, trajectory metrics,
   thresholds, operations, and overall status in the research dossier.

The deeper battery now includes a separate reference implementation: centered
finite differences, a discrete pressure projection, and Heun RK2. It is checked against
a semi-discrete exact decaying-shear mode and also runs the Taylor-Green initial data.
This is algorithmically independent from the Fourier pseudo-spectral/RK4 solver, but
it is not independently certified CFD software and does not provide rigorous error
bounds. `NUMERICALLY_REPRODUCIBLE_LEAD` means only that the configured finite tests
passed. It is not a theorem or a proof of a Clay alternative.

## Scientific boundaries

The current numerical engine still covers the periodic, unforced Taylor-Green baseline. The
Halton explorer varies resolution, viscosity and time-step settings; it does not yet explore
every admissible initial condition or all forcing classes.
It does not implement forced alternatives C/D or rigorous continuum error bounds.
The separate proof track in `proof/` records the exact Clay claim, formal proof
obligations, Lean 4 kernel-build evidence, independent expert reviews, publication,
and acceptance status. `python scripts/proof_gate.py` reports missing items. Its
strongest status is `READY_FOR_EXTERNAL_EXPERT_REVIEW`; it can never declare the
problem solved or certify prize eligibility. The dossier remains NOT A PROOF and
NOT READY TO SUBMIT until an actual continuum proof exists and has been scrutinized.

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
