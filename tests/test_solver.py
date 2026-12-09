import numpy as np
import pytest

from navier_stokes import SpectralNavierStokes3D, taylor_green_vortex
from navier_stokes.audit import run_audit
from navier_stokes.experiment_plan import candidate_at, iter_candidate_stream
from navier_stokes.finite_difference import PeriodicFiniteDifference3D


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
    assert diag.viscous_dissipation == pytest.approx(2.0 * 0.1 * diag.enstrophy, rel=1e-10)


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
    report = run_audit(n=8, viscosity=0.01, dt=0.0005, final_time=0.002, output_dir=tmp_path)
    assert report["summary"]["millennium_prize_readiness"] == "NOT_ESTABLISHED"
    assert (tmp_path / "audit_report.json").exists()
    assert (tmp_path / "audit_report.md").exists()


import navier_stokes.verification as verification_module
from navier_stokes.verification import verify_candidate


def test_candidate_verification_records_repeatability_and_refinement(tmp_path):
    result = verify_candidate(
        n=8,
        viscosity=0.01,
        dt=0.0005,
        final_time=0.002,
        initial_report={"summary": {"numerical_status": "PASS"}},
        output_dir=tmp_path,
    )
    assert result["checks"][0]["status"] == "PASS"
    assert result["checks"][1]["status"] == "PASS"
    assert result["summary"]["checks_total"] == 10
    assert result["summary"]["checks_failed"] == 0
    assert result["summary"]["checks_inconclusive"] >= 1
    assert result["status"] == "INCONCLUSIVE"
    assert (
        result["checks"][-1]["name"]
        == "Concordancia entre los métodos espectral y de diferencias finitas"
    )
    assert result["checks"][-1]["status"] == "PASS"
    assert "operations" in result
    assert "trajectory_metrics" in result
    assert (tmp_path / "verification_report.json").exists()
    assert (tmp_path / "verification_report.md").exists()


def test_candidate_verification_rejects_failed_initial_audit(tmp_path):
    result = verify_candidate(
        n=8,
        viscosity=0.01,
        dt=0.0005,
        final_time=0.002,
        initial_report={"summary": {"numerical_status": "FAIL"}},
        output_dir=tmp_path,
    )
    assert result["status"] == "REJECTED"
    assert len(result["checks"]) == 1


def test_extendable_candidate_stream_is_reproducible_and_not_limited_to_27():
    first = list(iter_candidate_stream(40))
    second = list(iter_candidate_stream(40))
    assert len(first) == 40
    assert first == second
    assert candidate_at(28) == first[27]
    assert len(set(first)) == 40


def test_candidate_stream_rejects_invalid_budget():
    with pytest.raises(ValueError):
        list(iter_candidate_stream(0))


def test_independent_finite_difference_solver_preserves_discrete_incompressibility():
    n = 8
    solver = PeriodicFiniteDifference3D(n=n, viscosity=0.01)
    solver.set_velocity(taylor_green_vortex(n))
    for _ in range(4):
        solver.step(0.0005)
    diagnostics = solver.diagnostics()
    assert diagnostics["finite"]
    assert diagnostics["divergence_rms"] < 1e-10


def test_independent_finite_difference_shear_matches_semidiscrete_exact_mode():
    n = 8
    nu = 0.01
    dt = 0.0005
    final_time = 0.002
    h = 2.0 * np.pi / n
    coordinate = np.arange(n) * h
    _, y, _ = np.meshgrid(coordinate, coordinate, coordinate, indexing="ij")
    initial = np.stack((np.sin(y), np.zeros_like(y), np.zeros_like(y)))
    solver = PeriodicFiniteDifference3D(n=n, viscosity=nu)
    solver.set_velocity(initial)
    for _ in range(round(final_time / dt)):
        solver.step(dt)
    eigenvalue = 2.0 * (np.cos(h) - 1.0) / h**2
    exact = np.exp(nu * eigenvalue * final_time) * initial
    relative_error = np.linalg.norm(solver.velocity() - exact) / np.linalg.norm(exact)
    assert relative_error < 1e-7
    assert solver.diagnostics()["divergence_rms"] < 1e-10


def test_candidate_verification_rejects_independent_solver_disagreement(tmp_path, monkeypatch):
    def deliberately_wrong_reference_solver(n, nu, dt, final_time):
        wrong_field = np.zeros((3, n, n, n), dtype=np.float64)
        return wrong_field, {
            "all_states_finite": True,
            "maximum_divergence_rms": 0.0,
        }

    monkeypatch.setattr(
        verification_module,
        "_integrate_independent_taylor_green",
        deliberately_wrong_reference_solver,
    )
    result = verify_candidate(
        n=8,
        viscosity=0.01,
        dt=0.0005,
        final_time=0.002,
        initial_report={"summary": {"numerical_status": "PASS"}},
        output_dir=tmp_path,
    )
    agreement = result["checks"][-1]
    assert (
        agreement["name"]
        == "Concordancia entre los m\u00e9todos espectral y de diferencias finitas"
    )
    assert agreement["status"] == "FAIL"
    assert result["status"] == "REJECTED"
