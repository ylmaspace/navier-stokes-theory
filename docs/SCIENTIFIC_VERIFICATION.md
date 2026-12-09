# Scientific verification protocol (v0.3)

## Evidence states

Every finite-run filter returns PASS, FAIL, or INCONCLUSIVE. PASS means only that the
stated finite benchmark criterion was measured and met. FAIL rejects that criterion.
INCONCLUSIVE covers measurements below the numerical floor or insufficient evidence.
Aggregation never promotes INCONCLUSIVE to PASS.

## Temporal and spatial convergence

At least three time steps are required at fixed spatial resolution and final time.
For expected order p and refinement factor r, estimate p_obs = log_r(e_coarse/e_fine).
Errors at or below the floating-point/noise floor are INCONCLUSIVE, not successful.
Spatial convergence is separate and requires at least three spatial resolutions.
The nested-grid helper currently supports factor-two grids only.

## Physics diagnostics

Record divergence through the full trajectory, energy change, integrated viscous
dissipation, enstrophy, vorticity, CFL history and high-mode spectral energy. A finite
discrete residual is not a rigorous continuum error bound.

## REALITY CROSS-CHECK

The optional science extra installs SciPy, SymPy and mpmath. The cross-check compares
the Fourier RK4 implementation against SciPy DOP853, checks the scalar shear-mode ODE
symbolically with SymPy, and uses a 60-digit mpmath reference. This is one exact finite
classical benchmark, not a general CFD certification.

Dedalus, FEniCSx, PETSc, JAX and QuTiP are detected if installed but are not executed
by this benchmark. QuTiP is a quantum-systems library, not a solver for classical
incompressible Navier-Stokes equations. No quantum/classical model equivalence is claimed.

## Mathematical limits

Finite-resolution experiments cannot prove global regularity, uniqueness or blow-up.
Any such claim requires a rigorous argument under one exact official formulation,
including every hypothesis and a justified continuum limit.
