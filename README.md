# Navier–Stokes Theory Lab

**Status:** research software in development — not a proof of the Navier–Stokes Millennium Problem.

This repository is a CPU-first, reproducible computational laboratory for exploring the 3D incompressible Navier–Stokes equations, testing numerical methods, and auditing candidate evidence for possible loss of regularity.

> Numerical experiments can suggest questions and falsify numerical claims, but finite-resolution simulations do not prove global existence, uniqueness, or blow-up.

## Scientific scope

The 3D incompressible equations on a periodic domain are

\[
\partial_t u +(u\cdot\nabla)u = -\nabla p + \nu\Delta u + f,\qquad \nabla\cdot u=0.
\]

The project prioritizes transparent discretizations, convergence studies, invariant/energy diagnostics, and independent verification. The initial implementation targets periodic Fourier pseudo-spectral experiments on CPU.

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
python -m pip install -e '.[dev]'
pytest
ns3d-audit
python -m navier_stokes --help
```

## Current limitations

This is experimental research software, not validated production CFD software. The baseline solver uses a periodic box, a Fourier pseudo-spectral spatial discretization, 2/3 dealiasing, and explicit time stepping. It is intended for modest CPU grids. It has no rigorous error bounds or singularity detector. The audit command tests selected numerical identities and exact solutions, then explicitly reports that Clay-level proof readiness is not established.

## Research integrity

Every reported experiment should include the configuration, code revision, grid resolution, time-step history, CFL history, energy/enstrophy diagnostics, and convergence comparisons. Never describe a finite-grid growth event as a mathematical proof of blow-up.

## License

MIT (see LICENSE).
