# Navier–Stokes Theory Lab

## Ejecutar el motor de investigación de Navier-Stokes Lab

En Windows, prepara el entorno una sola vez:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,science]"
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
```

Después inicia el laboratorio:

```powershell
.\.venv\Scripts\python.exe run.py
```

Al abrirse, solo tendrás que elegir entre **1 y 11 investigaciones** o **MAX** para mantenerlo funcionando hasta detenerlo. No necesitas escribir comandos para arrancar. Si una investigación supera todas las comprobaciones configuradas, su informe se abrirá automáticamente en el Bloc de notas.

Teclas durante la ejecución: **P** pausar, **R** reanudar, **D** detener y guardar, **E** ver el estado, **I** abrir los informes, **Q** salir de forma segura.


**Status:** research software in development — not a proof of the Navier–Stokes Millennium Problem.

This repository is a CPU-first, reproducible computational laboratory for exploring the 3D incompressible Navier–Stokes equations, testing numerical methods, and auditing candidate evidence for possible loss of regularity.

> Numerical experiments can suggest questions and falsify numerical claims, but finite-resolution simulations do not prove global existence, uniqueness, or blow-up.

## Scientific scope

The 3D incompressible equations on a periodic domain are

\[
\partial_t u +(u\cdot\nabla)u = -\nabla p + \nu\Delta u + f,\qquad \nabla\cdot u=0.
\]

The project prioritizes transparent discretizations, convergence studies, invariant/energy diagnostics, and independent verification. The primary solver uses periodic Fourier pseudo-spectral experiments on CPU. A separate
centered finite-difference/Heun reference solver is used for independent finite-grid
cross-checks. The candidate explorer uses a deterministic adaptive search with finite-budget or
run-until-stopped operation. It begins with eight Halton warm-up samples, ranks prior
experiments by their finite-grid screening outcomes, then proposes local variations
around the best-ranked configurations. Every fourth proposal is reserved for Halton
exploration to preserve coverage. The learning score is a sampling heuristic only:
it never changes any scientific threshold or acceptance decision. Candidate history,
proposal provenance, and failed/inconclusive check names are stored in the run records
and checkpoint, so the search resumes with its learned history.

## Repository map

- docs/ — mathematical formulation, numerical-method notes, validation protocol, research roadmap.
- src/navier_stokes/ — solver, diagnostics, and command-line interface.
- tests/ — deterministic unit and regression tests.
- reports/ — generated audit reports (ignored by Git).
- examples/ — reproducible example configurations.
- .github/workflows/ — continuous integration.

## Quick start

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e '.[dev,science]'
pytest
ns3d-audit
python -m navier_stokes --help
ns3d-reality --n 16 --nu 0.1 --dt 0.001 --final-time 0.01
```

## Scientific verification v0.4

The verification engine uses PASS, FAIL, and INCONCLUSIVE states. Refinement errors
below the numerical resolution floor are INCONCLUSIVE, never automatic passes.
The optional science extra enables REALITY CROSS-CHECK: a finite shear-mode benchmark
contrasted with SciPy DOP853, a SymPy symbolic identity, and a 60-digit mpmath reference.
This cross-check is independent for that analytic benchmark only; it is not general CFD
certification or a proof of a continuum theorem. Quantum packages are not used to solve
the classical Navier-Stokes equations.

See [docs/SCIENTIFIC_VERIFICATION.md](docs/SCIENTIFIC_VERIFICATION.md).

## Unforced vorticity research (v0.4)

The audit and command-line runner support three periodic, unforced initial-data families:
Taylor-Green, ABC Beltrami, and seeded random solenoidal fields. The ABC field is a
Beltrami benchmark with an analytic exponential viscous-decay reference. The random
family is reproducible for a fixed seed; spatial refinement is deliberately INCONCLUSIVE
because independent grid-size realizations are not a common nested initial datum.

Every solver diagnostic records vortex-stretching production
\(\langle\omega\cdot S\omega\rangle\), viscous enstrophy dissipation
\(\nu\langle|\nabla\omega|^2\rangle\), and their difference. Reports include
the sampled enstrophy budget, the sampled time integral of \(\|\omega\|_\infty\)
(BKM-related diagnostic), and low/middle/high Fourier energy fractions.

Example commands:

    ns3d-audit --n 12 --nu 0.01 --dt 0.0005 --final-time 0.01 --initial-condition abc-beltrami
    ns3d --n 16 --nu 0.01 --steps 100 --initial-condition random-solenoidal --seed 42

The BKM-related finite-grid integral and all enstrophy/energy budget residuals are
diagnostics of a sampled numerical trajectory only. They are not continuum bounds,
not proof of global regularity, and not proof of blow-up. The solver has no forcing
term; each report explicitly records f=0. See
[docs/SCIENTIFIC_VERIFICATION.md](docs/SCIENTIFIC_VERIFICATION.md).

## Current limitations

This is experimental research software, not validated production CFD software. The baseline solver uses a periodic box, a Fourier pseudo-spectral spatial discretization, 2/3 dealiasing, and explicit time stepping. It is intended for modest CPU grids. It has no rigorous error bounds or singularity detector. The independent reference solver
is a cross-check, not a validated general-purpose CFD package. The separate `proof/`
track and `scripts/proof_gate.py` enforce a formalization/review evidence checklist, but
software never declares a Millennium solution.

## Research integrity

Every reported experiment should include the configuration, code revision, grid resolution, time-step history, CFL history, energy/enstrophy diagnostics, and convergence comparisons. Never describe a finite-grid growth event as a mathematical proof of blow-up.

## License

MIT (see LICENSE).
