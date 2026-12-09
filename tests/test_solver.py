import numpy as np
import pytest

from navier_stokes import SpectralNavierStokes3D, taylor_green_vortex
from navier_stokes.audit import run_audit


def make_solver(n=8, nu=0.1):
    solver = SpectralNavierStokes3D(n=n, viscosity=nu)
    solver.set_velocity(taylor_green_vortex(n))
    return solver


def test_taylor_green_is_divergence_free():
    assert make_solver().diagnostics(0.0).divergence_rms < 1e-12


def test_projection_removes_divergence():
    solver = SpectralNavierStokes3D(n=8, viscosity=0.1)
    rng = np.random.default_rng(42)
    solver.set_velocity(rng.normal(size=(3, 8, 8, 8)))
    assert solver.diagnostics(0.0).divergence_rms < 1e-11


def test_viscous_flow_loses_kinetic_energy():
    solver = make_solver(n=8, nu=0.2)
    before = solver.diagnostics(0.0).kinetic_energy
    for _ in range(10):
        solver.step(0.001)
    assert solver.diagnostics(0.01).kinetic_energy < before


def test_adaptive_time_step_is_positive_and_respects_cap():
    dt = make_solver().suggest_dt(cfl_target=0.3, dt_max=0.002)
    assert 0.0 < dt <= 0.002


def test_viscous_dissipation_matches_twice_viscosity_enstrophy():
    diag = make_solver().diagnostics(0.0)
    assert diag.viscous_dissipation == pytest.approx(
        2.0 * 0.1 * diag.enstrophy, rel=1e-10
    )


@pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf")])
def test_step_rejects_invalid_dt(bad_dt):
    with pytest.raises(ValueError):
        make_solver().step(bad_dt)


def test_rejects_complex_velocity():
    solver = SpectralNavierStokes3D(n=8, viscosity=0.1)
    with pytest.raises(ValueError, match="real-valued"):
        solver.set_velocity(np.ones((3, 8, 8, 8), dtype=np.complex128))


def test_rejects_nonfinite_physical_parameters():
    with pytest.raises(ValueError):
        SpectralNavierStokes3D(n=8, viscosity=float("nan"))


def test_solver_stays_finite_and_nearly_incompressible():
    solver = make_solver()
    for _ in range(5):
        solver.step(0.001)
    assert np.all(np.isfinite(solver.velocity()))
    assert solver.diagnostics(0.005).divergence_rms < 1e-10


def test_audit_writes_machine_and_human_readable_reports(tmp_path):
    report = run_audit(
        n=8, viscosity=0.01, dt=0.0005, final_time=0.002, output_dir=tmp_path
    )
    assert report["summary"]["millennium_prize_readiness"] == "NOT_ESTABLISHED"
    assert (tmp_path / "audit_report.json").exists()
    assert (tmp_path / "audit_report.md").exists()


from navier_stokes.verification import verify_candidate


def test_candidate_verification_records_repeatability_and_refinement(tmp_path):
    result = verify_candidate(
        n=8, viscosity=0.01, dt=0.0005, final_time=0.002,
        initial_report={"summary": {"numerical_status": "PASS"}},
        output_dir=tmp_path,
    )
    assert result["checks"][0]["status"] == "PASS"
    assert result["checks"][1]["status"] == "PASS"
    assert result["summary"]["checks_total"] == 7
    assert result["summary"]["checks_failed"] == 0
    assert result["status"] == "NUMERICALLY_REPRODUCIBLE"
    assert "operations" in result
    assert "trajectory_metrics" in result
    assert (tmp_path / "verification_report.json").exists()
    assert (tmp_path / "verification_report.md").exists()


def test_candidate_verification_rejects_failed_initial_audit(tmp_path):
    result = verify_candidate(
        n=8, viscosity=0.01, dt=0.0005, final_time=0.002,
        initial_report={"summary": {"numerical_status": "FAIL"}},
        output_dir=tmp_path,
    )
    assert result["status"] == "REJECTED"
    assert len(result["checks"]) == 1
