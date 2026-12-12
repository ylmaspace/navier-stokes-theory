# Scientific verification protocol (v0.4)

## Scope and equation

The current research engine targets the 3D incompressible Navier-Stokes equations
on the periodic torus with strictly positive viscosity and exactly zero external
forcing:

\[
\partial_t u +(u\cdot\nabla)u=-\nabla p+\nu\Delta u,\qquad
\nabla\cdot u=0,\qquad f=0,\qquad \nu>0.
\]

This is an experimental finite-grid laboratory. It does not quantify over every
admissible initial datum and does not provide a rigorous continuum error estimate.

## Initial-data families

- Taylor-Green: reproducible periodic regression and nonlinear interaction benchmark.
- ABC Beltrami: curl(u)=kappa*u; the unforced viscous solution has exact decay
  u(t)=exp(-nu*kappa^2*t)u(0). This is an analytic solver benchmark, not a blow-up candidate.
- Random solenoidal: seeded smooth periodic field, projected in Fourier space and
  normalized to the requested RMS amplitude. The same seed reproduces the same field
  at a fixed N. Different N values are independently generated, so their spatial
  comparison is INCONCLUSIVE rather than falsely labelled convergence.

## Vorticity-stretching / enstrophy budget

Let omega=curl(u) and S=(grad(u)+grad(u)^T)/2. For a smooth, divergence-free,
unforced periodic solution:

\[
\frac{1}{2}\frac{d}{dt}\langle|\omega|^2\rangle
=\langle\omega\cdot S\omega\rangle
-\nu\langle|\nabla\omega|^2\rangle.
\]

The solver records the instantaneous stretching production and viscous enstrophy
dissipation. The audit integrates both sampled histories with the composite
trapezoidal rule and reports the residual in the integrated budget. The residual
tests internal consistency of this discrete run; it is not a continuum theorem.

## BKM-related diagnostic

The report records a sampled approximation to

\[
\int_0^T \|\omega(t)\|_\infty\,dt.
\]

The Beale-Kato-Majda-type continuation criterion is a mathematical continuum
statement. A finite-grid, finite-time sampled integral cannot certify finiteness
of the continuum quantity, nor infer blow-up from apparent growth.

## Spectral energy distribution

The report divides the finite-grid kinetic spectral energy into low, middle, and
high radial-frequency bands. These fractions describe the retained discrete field.
The high band is not an aliasing certificate and the spectral tail is not a proof
of regularity or singularity.

## Evidence states

Every finite-run filter returns PASS, FAIL, or INCONCLUSIVE. PASS means only that
the stated finite benchmark criterion was measured and met. FAIL rejects that
criterion. INCONCLUSIVE covers measurements below the numerical floor or
insufficient evidence. Aggregation never promotes INCONCLUSIVE to PASS.

## Convergence

At least three time steps are required at fixed spatial resolution and final time.
For expected order p and refinement factor r, estimate
p_obs = log_r(e_coarse/e_fine). Errors at or below the floating-point/noise floor
are INCONCLUSIVE, not successful. Spatial convergence is separate and requires
at least three spatial resolutions and a common initial datum.

## REALITY CROSS-CHECK

The optional science extra installs SciPy, SymPy and mpmath. The cross-check compares
the Fourier RK4 implementation against SciPy DOP853, checks the scalar shear-mode
ODE symbolically with SymPy, and uses a 60-digit mpmath reference. This is one
exact finite classical benchmark, not a general CFD certification.

## Mathematical limits

Finite-resolution experiments cannot prove global regularity, uniqueness or
blow-up. Any such claim requires a rigorous argument under one exact official
formulation, including every hypothesis and a justified continuum limit.
