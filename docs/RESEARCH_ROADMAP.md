# Research roadmap

## Phase 0 — reproducible baseline (this release)

- [x] CPU-only Fourier pseudo-spectral solver
- [x] Leray projection and 2/3 truncation
- [x] RK4 time integration
- [x] Energy, enstrophy, vorticity, divergence, and CFL diagnostics
- [x] Unit tests and CI
- [ ] Independent numerical review

## Phase 1 — numerical reliability

- Add adaptive time stepping with explicit stability controls.
- Add energy-budget residual reporting.
- Add automated grid/time-step refinement studies.
- Add benchmark comparisons against published periodic-flow cases.
- Add checkpoint/restart and machine-readable run metadata.

## Phase 2 — analysis tooling

- Add vorticity-stretching diagnostics and scale-localized spectra.
- Add carefully documented regularity-criterion monitors.
- Add uncertainty and truncation sensitivity reports.
- Separate observations from mathematically justified conclusions.

## Phase 3 — rigorous verification

- Investigate validated numerics, interval arithmetic, and a posteriori bounds.
- Explore formalized lemmas in Lean only where mathematical statements and assumptions are explicit.
- Require independent expert review before making any claim relevant to the Clay problem.

## Research principle

The objective is not to make a plot that appears to blow up. The objective is to build a trustworthy chain from equations, through discretization and error analysis, to conclusions that withstand independent scrutiny.
