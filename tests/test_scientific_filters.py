import numpy as np
import pytest

from navier_stokes.scientific_filters import (
    aggregate_status,
    aliasing_tail_fraction,
    at_least_three_resolutions,
    cfl_bound,
    complete_trajectory,
    dissipation_identity,
    divergence_bound,
    energy_balance,
    finite_ratio,
    finite_values,
    nested_grid_difference,
    nonnegative_dissipation,
    observed_order,
    perturbation_response,
    reproducibility_difference,
    richardson_extrapolate,
    spatial_convergence,
    temporal_convergence,
)


def test_01_finite_filter_rejects_nan():
    assert finite_values([1, np.nan]).status == "FAIL"


def test_02_finite_filter_accepts_finite_vector():
    assert finite_values([1, 2, 3]).status == "PASS"


def test_03_incomplete_trajectory_fails():
    assert complete_trajectory(9, 10).status == "FAIL"


def test_04_complete_trajectory_passes():
    assert complete_trajectory(10, 10).status == "PASS"


def test_05_infinite_ratio_fails():
    assert finite_ratio(float("inf"), 2).status == "FAIL"


def test_06_zero_denominator_is_inconclusive():
    assert finite_ratio(1, 0).status == "INCONCLUSIVE"


def test_07_temporal_error_below_floor_is_inconclusive():
    result = temporal_convergence([1e-18, 5e-19], resolution_floor=1e-15)
    assert result.status == "INCONCLUSIVE"


def test_08_rk4_observed_order_is_four():
    result = temporal_convergence([1.6e-4, 1e-5], resolution_floor=1e-12)
    assert result.status == "PASS"
    assert result.value["observed_order"] == pytest.approx(4)


def test_09_temporal_error_growth_fails():
    assert temporal_convergence([1e-4, 2e-4], resolution_floor=1e-12).status == "FAIL"


def test_10_spatial_convergence_uses_three_levels():
    result = spatial_convergence(
        [4e-3, 1e-3], minimum_order=1.5, resolution_floor=1e-12
    )
    assert result.status == "PASS"
    assert result.value["observed_order"] == pytest.approx(2)


def test_11_spatial_floor_is_inconclusive():
    result = spatial_convergence([1e-18, 1e-19], resolution_floor=1e-15)
    assert result.status == "INCONCLUSIVE"


def test_12_observed_order_rejects_zero_error():
    with pytest.raises(ValueError):
        observed_order([1e-3, 0])


def test_13_richardson_extrapolation():
    assert richardson_extrapolate(1.25, 1.0625, 2, 2) == pytest.approx(1)


def test_14_energy_balance():
    assert energy_balance(-0.2, 0.2, 1e-12).status == "PASS"


def test_15_divergence_history_checks_every_step():
    assert divergence_bound([1e-12, 1e-4, 1e-12], 1e-8).status == "FAIL"


def test_16_dissipation_identity_detects_mismatch():
    assert dissipation_identity(1, 0.5).status == "FAIL"


def test_17_cfl_history_detects_single_excessive_step():
    assert cfl_bound([0.1, 0.2, 0.9], 0.5).status == "FAIL"


def test_18_aliasing_tail_detects_high_mode_energy():
    energy = np.zeros((12, 12, 12))
    energy[0, 0, 0] = 1
    energy[5, 0, 0] = 9
    assert aliasing_tail_fraction(energy) > 0.8


def test_19_nested_grid_restriction_compares_common_nodes():
    coarse = np.ones((2, 2, 2))
    fine = np.ones((4, 4, 4))
    assert nested_grid_difference(coarse, fine) == pytest.approx(0)


def test_20_reproducibility_compares_arrays():
    first = np.arange(8.0)
    assert reproducibility_difference(first, first.copy()).status == "PASS"


def test_21_zero_input_perturbation_is_inconclusive():
    result = perturbation_response(np.zeros(4), np.ones(4), 0)
    assert result.status == "INCONCLUSIVE"


def test_22_resolution_sequence_requires_three_increasing_values():
    assert at_least_three_resolutions([8, 16, 32]).status == "PASS"
    assert at_least_three_resolutions([8, 8, 32]).status == "FAIL"


def test_23_negative_dissipation_fails():
    assert nonnegative_dissipation([0.1, -0.01]).status == "FAIL"


def test_24_aggregate_never_promotes_inconclusive():
    assert aggregate_status(["PASS", "INCONCLUSIVE"]) == "INCONCLUSIVE"
    assert aggregate_status(["PASS", "FAIL"]) == "REJECTED"


def test_25_invalid_spectral_energy_is_rejected():
    with pytest.raises(ValueError):
        aliasing_tail_fraction(np.full((4, 4, 4), np.nan))


def test_26_heun_rk2_observed_order_is_two():
    def heun_decay_error(step):
        steps = round(1.0 / step)
        value = 1.0
        for _ in range(steps):
            first = -value
            stage = value + step * first
            second = -stage
            value += 0.5 * step * (first + second)
        return abs(value - np.exp(-1.0))

    coarse = heun_decay_error(0.1)
    fine = heun_decay_error(0.05)
    assert observed_order([coarse, fine]) == pytest.approx(2.0, abs=0.1)
