# Numerical methods in version 0.1

## Spatial discretization

The baseline uses a Fourier pseudo-spectral representation on a periodic cube. Derivatives are evaluated by multiplying Fourier coefficients by i k_j. The nonlinear advective term is evaluated in physical space and transformed back.

A rectangular 2/3 truncation mask is applied to reduce aliasing in quadratic products. This is a standard baseline choice, not a complete error-control strategy. Resolution studies remain mandatory.

## Incompressibility

The Fourier-space Leray projector is

    P_hat(v)(k) = v_hat(k) - k (k dot v_hat(k)) / |k|^2, for k != 0.

The zero mode is left unchanged. This enforces the divergence-free condition up to floating-point and transform error.

## Time integration

Classical explicit fourth-order Runge-Kutta (RK4) with fixed time step is used. It is simple and transparent, but it is not adaptive and does not guarantee stability for arbitrary dt. Users must monitor the CFL diagnostic and repeat experiments with smaller time steps.

## Resource profile

Storage and FFT cost scale with the number of grid points, N^3. The code is intended for small CPU experiments. It avoids GPU requirements. Large resolutions may be memory- and time-intensive.

## Deliberate omissions

Version 0.1 has no forcing model, no adaptive time stepping, no rigorous a posteriori error estimator, no interval arithmetic, and no theorem prover integration. These are explicit limitations, not hidden capabilities.
