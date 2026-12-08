# Research roadmap

## Phase 0 — numerical baseline and audit (version 0.2.0)

- [x] CPU-only periodic Fourier pseudo-spectral solver
- [x] Leray projection and rectangular 2/3 truncation
- [x] RK4 time integration and conservative adaptive-step heuristic
- [x] Energy, enstrophy, vorticity, divergence, CFL, and dissipation diagnostics
- [x] Exact shear-flow regression and temporal refinement check
- [x] Nested-grid comparison and energy-budget audit report
- [x] Machine-readable JSON and human-readable Markdown report
- [ ] Independent numerical-analysis review

## Phase 1 — numerical reliability

- Add higher-order and independent time integrators.
- Add pressure reconstruction and residual evaluation.
- Add systematic resolution/time-step convergence matrices and spectral-tail checks.
- Add rigorous a posteriori error bounds or validated numerics.
- Add benchmark comparisons against published periodic-flow cases.
- Add checkpoint/restart and full run metadata.

## Phase 2 — theorem-facing analysis

- Study vorticity stretching and scale-localized spectra.
- Implement regularity-criterion monitors with their hypotheses stated explicitly.
- Reproduce and independently review published proof packages and formalizations.
- Keep numerical observations separate from theorem-level conclusions.

## Phase 3 — rigorous mathematics

- Formulate a precise target among Clay alternatives A–D.
- Develop a complete analytic proof with all hypotheses checked against Fefferman's statement.
- Formalize key lemmas where feasible and independently audit the formalization.
- Obtain expert scrutiny and community acceptance.

## Research principle

No graph, finite simulation, machine-learning prediction, or automated checklist can certify a continuum theorem. The project must never label a numerical run as a proof of singularity or global regularity.
