import numpy as np
import pytest

from navier_stokes import SpectralNavierStokes3D, taylor_green_vortex


def make_solver(n=8, nu=0.1):
    solver = SpectralNavierStokes3D(n=n, viscosity=nu)
    solver.set_velocity(taylor_green_vortex(n))
    return solver


def test_taylor_green_is_divergence_free():
    solver = make_solver()
    assert solver.diagnostics(0.0).divergence_rms < 1e-12


def test_projection_removes_divergence():
    solver = SpectralNavierStokes3D(n=8, viscosity=0.1)
    rng = np.random.default_rng(42)
    velocity = rng.normal(size=(3, 8, 8, 8))
    solver.set_velocity(velocity)
    assert solver.diagnostics(0.0).divergence_rms < 1e-11


def test_viscous_flow_loses_kinetic_energy():
    solver = make_solver(n=8, nu=0.2)
    before = solver.diagnostics(0.0).kinetic_energy
    for _ in range(10):
        solver.step(0.001)
    after = solver.diagnostics(0.01).kinetic_energy
    assert after < before


def test_adaptive_time_step_is_positive_and_respects_cap():
    solver = make_solver()
    dt = solver.suggest_dt(cfl_target=0.3, dt_max=0.002)
    assert 0.0 < dt <= 0.002


def test_viscous_dissipation_is_nonnegative():
    solver = make_solver()
    assert solver.diagnostics(0.0).viscous_dissipation >= 0.0


def test_step_rejects_nonpositive_dt():
    solver = make_solver()
    with pytest.raises(ValueError):
        solver.step(0.0)


def test_solver_stays_finite_and_nearly_incompressible():
    solver = make_solver()
    for _ in range(5):
        solver.step(0.001)
    assert np.all(np.isfinite(solver.velocity()))
    assert solver.diagnostics(0.005).divergence_rms < 1e-10
