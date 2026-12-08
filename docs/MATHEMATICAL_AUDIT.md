# Mathematical and numerical audit specification

## Continuum problem versus discretization

The target equations are

    partial_t u + (u · grad)u = -grad p + nu Delta u + f,    div u = 0.

The implementation stores finitely many Fourier coefficients on a periodic cube. It therefore evolves a finite-dimensional truncated approximation. It does not represent every smooth initial datum, all spatial frequencies, or a proof over all future times.

## Discrete operations audited

1. Fourier differentiation: each derivative multiplies a coefficient by i k_j.
2. Leray projection: P(v) = v - k(k·v)/|k|² for nonzero wave number; the zero mode is unchanged.
3. Nonlinearity: (u·grad)u is evaluated in physical space, transformed, and truncated with a rectangular 2/3 mask.
4. Viscosity: -nu |k|² u_hat.
5. Time stepping: classical explicit RK4. Its stability region is finite; the step suggestion is a heuristic, not a proof of stability or accuracy.
6. Kinetic energy: E = 1/2 mean(|u|²).
7. Enstrophy: Z = 1/2 mean(|curl u|²).
8. Dissipation: D = nu mean(|grad u|²). For a periodic divergence-free field, integration by parts gives mean(|grad u|²) = mean(|curl u|²), hence D = 2 nu Z.

## Defects found and corrected in version 0.2.0

- CFL underestimated: the old diagnostic used Euclidean speed. The multidimensional advective rate now uses max_x (|u_1|+|u_2|+|u_3|)/dx.
- Invalid floating-point inputs: NaN and infinity could pass positivity checks. Physical parameters, time steps, diagnostic times, and adaptive-step controls now require finite values.
- Complex velocity could silently be reduced to its real part in diagnostics. Complex input is now rejected.
- Diffusive step suggestion used all Nyquist modes, including modes removed by dealiasing. It now uses the largest retained wave number.
- No exact-solution regression existed. The audit now checks a decaying shear flow with a known analytic solution and compares RK4 time-step refinement.
- CI failed before tests because the GitHub runner initialized a SHA-1 repository while the remote uses SHA-256 object IDs. The workflow now sets Git's init.defaultObjectFormat to sha256 before checkout.

## Automated audit

Run:

    ns3d-audit

The command writes reports/audit_report.md and reports/audit_report.json. It checks divergence, finite values, energy monotonicity, the vorticity-gradient identity, integrated energy budget, exact shear-flow agreement, RK4 temporal refinement, and a nested-grid comparison.

A passing report is evidence only for selected finite computations. It is not a convergence theorem, an a posteriori error bound, or a proof of regularity or blow-up.

## Clay alternatives and prize process

The official problem asks for a proof of at least one of A–D. A/B concern unforced global smoothness for every admissible smooth divergence-free initial datum, on whole space or the periodic torus. C/D concern a forced breakdown example meeting the precise smoothness, decay/periodicity, and bounded-energy hypotheses. This repository's current periodic, unforced, finite-mode solver proves none of them.

Clay's published rules require publication in a qualifying outlet, at least two years after publication, and general acceptance in the global mathematics community before consideration. CMI does not accept direct submissions. These are institutional criteria and cannot be evaluated by this numerical audit.

As of 8 December 2026, CMI's Navier–Stokes page is labelled Active. CMI's 11 September statement acknowledges an announcement that the problem had apparently been settled and says evaluation is deliberately unhurried. OpenAI publicly described a claimed forced breakdown proof for C and D on 8 September 2026 and published a paper and Lean formalization; OpenAI also stated it did not intend to claim the prize. These claims are not a prize award. This repository does not independently verify that proof.

## Sources

- Clay problem page: https://www.claymath.org/millennium/navier-stokes-equation/
- Fefferman official formulation: https://www.claymath.org/wp-content/uploads/2022/06/navierstokes.pdf
- Clay prize rules: https://www.claymath.org/millennium-problems/rules/
- Clay Navier–Stokes statement (11 September 2026): https://www.claymath.org/news/navier-stokes-announcement/
- OpenAI publication (8 September 2026): https://openai.com/index/navier-stokes-solution/
- OpenAI paper: https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf
