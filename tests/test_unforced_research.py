import numpy as np
import pytest

from navier_stokes.initial_conditions import (
    abc_beltrami_vortex,
    make_initial_condition,
    random_solenoidal_vortex,
)
from navier_stokes.research_diagnostics import enstrophy_budget, trapezoid_integral
from navier_stokes.solver import SpectralNavierStokes3D


def _curl(field, length):
    n = field.shape[1]
    modes = np.fft.fftfreq(n, d=1.0 / n)
    mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
    factor = 2.0 * np.pi / length
    spectrum = np.fft.fftn(field, axes=(1, 2, 3))
    curl_hat = np.stack((
        1j * factor * (my * spectrum[2] - mz * spectrum[1]),
        1j * factor * (mz * spectrum[0] - mx * spectrum[2]),
        1j * factor * (mx * spectrum[1] - my * spectrum[0]),
    ))
    return np.fft.ifftn(curl_hat, axes=(1, 2, 3)).real


def test_01_abc_field_has_expected_shape_and_dtype():
    field = abc_beltrami_vortex(12)
    assert field.shape == (3, 12, 12, 12)
    assert field.dtype == np.float64


def test_02_abc_field_is_divergence_free():
    solver = SpectralNavierStokes3D(12, 0.1)
    solver.set_velocity(abc_beltrami_vortex(12))
    assert solver.diagnostics(0.0).divergence_rms < 1e-12


def test_03_abc_field_is_beltrami():
    field = abc_beltrami_vortex(12, length=2.0 * np.pi, wave_number=1)
    assert np.linalg.norm(_curl(field, 2.0 * np.pi) - field) / np.linalg.norm(field) < 1e-12


def test_04_abc_field_supports_integer_wave_numbers():
    field = abc_beltrami_vortex(18, wave_number=2)
    assert np.linalg.norm(_curl(field, 2.0 * np.pi) - 2.0 * field) / np.linalg.norm(field) < 1e-12


def test_05_abc_unforced_viscous_decay_matches_exact_solution():
    n, nu, dt, final_time = 12, 0.1, 0.0005, 0.01
    initial = abc_beltrami_vortex(n)
    solver = SpectralNavierStokes3D(n, nu)
    solver.set_velocity(initial)
    for _ in range(round(final_time / dt)):
        solver.step(dt)
    exact = np.exp(-nu * final_time) * initial
    relative_error = np.linalg.norm(solver.velocity() - exact) / np.linalg.norm(exact)
    assert relative_error < 1e-9


def test_06_abc_vorticity_stretching_integral_is_zero():
    solver = SpectralNavierStokes3D(12, 0.1)
    solver.set_velocity(abc_beltrami_vortex(12))
    assert abs(solver.diagnostics(0.0).vorticity_stretching) < 1e-11


def test_07_abc_enstrophy_dissipation_matches_analytic_value():
    nu = 0.1
    solver = SpectralNavierStokes3D(12, nu)
    solver.set_velocity(abc_beltrami_vortex(12))
    diag = solver.diagnostics(0.0)
    assert diag.enstrophy_dissipation == pytest.approx(2.0 * nu * diag.enstrophy, rel=1e-11)


def test_08_abc_enstrophy_balance_rate_is_viscous_decay():
    nu = 0.1
    solver = SpectralNavierStokes3D(12, nu)
    solver.set_velocity(abc_beltrami_vortex(12))
    diag = solver.diagnostics(0.0)
    assert diag.enstrophy_balance_rate == pytest.approx(-2.0 * nu * diag.enstrophy, rel=1e-10)


def test_09_random_initial_condition_is_reproducible():
    first = random_solenoidal_vortex(12, seed=123)
    second = random_solenoidal_vortex(12, seed=123)
    assert np.array_equal(first, second)


def test_10_random_initial_condition_changes_with_seed():
    first = random_solenoidal_vortex(12, seed=123)
    second = random_solenoidal_vortex(12, seed=124)
    assert not np.array_equal(first, second)


def test_11_random_initial_condition_is_divergence_free_after_projection():
    solver = SpectralNavierStokes3D(12, 0.01)
    solver.set_velocity(random_solenoidal_vortex(12, seed=5))
    assert solver.diagnostics(0.0).divergence_rms < 1e-11


def test_12_random_initial_condition_has_requested_rms_amplitude():
    field = random_solenoidal_vortex(12, seed=9, rms_amplitude=0.7)
    rms = np.sqrt(np.mean(np.sum(field * field, axis=0)))
    assert rms == pytest.approx(0.7, rel=1e-12)


def test_13_factory_selects_each_supported_family():
    for name in ("taylor-green", "abc-beltrami", "random-solenoidal"):
        assert make_initial_condition(name, 12, seed=3).shape == (3, 12, 12, 12)


def test_14_factory_rejects_unknown_family():
    with pytest.raises(ValueError, match="initial condition"):
        make_initial_condition("unknown", 12)


def test_15_abc_rejects_wave_number_above_dealias_band():
    with pytest.raises(ValueError, match="wave_number"):
        abc_beltrami_vortex(12, wave_number=5)


def test_16_random_rejects_boolean_seed():
    with pytest.raises(ValueError, match="seed"):
        random_solenoidal_vortex(12, seed=True)


def test_17_trapezoid_integral_handles_constant_history():
    assert trapezoid_integral([0, 1, 3], [2, 2, 2]) == pytest.approx(6.0)


def test_18_trapezoid_integral_handles_irregular_samples():
    assert trapezoid_integral([0, 1, 3], [0, 2, 2]) == pytest.approx(4.0)


def test_19_trapezoid_integral_rejects_nonmonotone_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        trapezoid_integral([0, 1, 1], [1, 2, 3])


def test_20_enstrophy_budget_closes_for_exact_linear_balance():
    report = enstrophy_budget([0, 1], [2.0, 1.5], [0.0, 0.0], [0.5, 0.5])
    assert report["relative_residual"] == pytest.approx(0.0, abs=1e-15)


def test_21_enstrophy_budget_exposes_a_mismatched_history():
    report = enstrophy_budget([0, 1], [2.0, 1.4], [0.0, 0.0], [0.5, 0.5])
    assert report["relative_residual"] > 0.0


def test_22_spectral_energy_bands_sum_to_one():
    solver = SpectralNavierStokes3D(12, 0.01)
    solver.set_velocity(abc_beltrami_vortex(12))
    bands = solver.spectral_energy_bands()
    assert sum(bands.values()) == pytest.approx(1.0, abs=1e-12)


def test_23_extended_diagnostics_are_finite():
    solver = SpectralNavierStokes3D(12, 0.01)
    solver.set_velocity(abc_beltrami_vortex(12))
    diag = solver.diagnostics(0.0, 0.001)
    values = [
        diag.vorticity_stretching,
        diag.enstrophy_dissipation,
        diag.enstrophy_balance_rate,
    ]
    assert np.all(np.isfinite(values))


def test_24_enstrophy_budget_rejects_nonincreasing_time_grid():
    with pytest.raises(ValueError, match="times must increase"):
        enstrophy_budget([0, 0], [1, 1], [0, 0], [0, 0])


def test_25_abc_audit_records_unforced_math_diagnostics(tmp_path):
    from navier_stokes.audit import run_audit

    report = run_audit(
        n=8,
        viscosity=0.01,
        dt=0.0005,
        final_time=0.002,
        output_dir=tmp_path,
        initial_condition="abc-beltrami",
    )
    assert report["configuration"]["external_forcing"].startswith("f = 0")
    assert report["configuration"]["initial_condition"] == "abc-beltrami"
    assert report["mathematical_diagnostics"]["proof_status"] == "NOT_PROVEN"
    assert report["mathematical_diagnostics"]["bkm_criterion"]["status"] == (
        "DIAGNOSTIC_ONLY_NOT_A_CONTINUUM_CERTIFICATE"
    )
    assert report["trajectory_diagnostics"]["enstrophy_budget"] is not None
    assert (tmp_path / "audit_report.md").exists()


def test_26_random_audit_does_not_claim_spatial_convergence(tmp_path):
    from navier_stokes.audit import run_audit

    report = run_audit(
        n=8,
        viscosity=0.01,
        dt=0.0005,
        final_time=0.0005,
        output_dir=tmp_path,
        initial_condition="random-solenoidal",
        seed=2026,
    )
    assert report["spatial_refinement_assessment"]["status"] == "INCONCLUSIVE"
    spatial_checks = [
        item for item in report["checks"]
        if item["name"] == "Refinamiento espacial con dato inicial común"
    ]
    assert len(spatial_checks) == 1
    assert spatial_checks[0]["status"] == "INCONCLUSIVE"



def test_27_abc_rejects_nonsequence_amplitudes():
    with pytest.raises(ValueError, match="amplitudes"):
        abc_beltrami_vortex(12, amplitudes=None)


def test_28_deep_verification_records_sampled_bkm_and_enstrophy_budget():
    from navier_stokes.verification import _integrate_taylor_green

    _, metrics = _integrate_taylor_green(
        n=8, nu=0.01, dt=0.0005, final_time=0.002
    )
    assert metrics["all_states_finite"] is True
    assert metrics["sampled_bkm_vorticity_sup_time_integral"] > 0.0
    assert metrics["enstrophy_budget"] is not None
    assert metrics["enstrophy_budget"]["relative_residual"] >= 0.0
