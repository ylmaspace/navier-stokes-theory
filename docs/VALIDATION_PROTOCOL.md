# Validation protocol

A run is exploratory until it passes all relevant checks.

1. Initial data: verify smoothness analytically and check the divergence numerically.
2. Projection: report the divergence RMS and maximum norm where available.
3. Time step: repeat with at least two smaller time steps; report CFL throughout, not only at the end.
4. Resolution: compare at least three spatial resolutions where feasible, using matched physical times and comparable spectral content.
5. Dealiasing: document the truncation rule and test sensitivity to it.
6. Energy balance: for unforced periodic flow, compare measured energy change with viscous dissipation. Do not expect exact conservation under finite precision and time discretization.
7. Reproducibility: record commit hash, Python/NumPy versions, CPU, configuration, and output files.
8. Interpretation: rapid growth of enstrophy or vorticity is not by itself evidence of a singularity.

## Minimum experiment record

- Git commit SHA
- Grid size and domain
- Viscosity and initial condition
- Time-step rule and maximum CFL
- Diagnostics and output interval
- Refinement comparisons
- Known numerical limitations
