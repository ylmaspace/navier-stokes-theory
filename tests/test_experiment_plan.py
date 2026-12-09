import pytest

from navier_stokes.experiment_plan import (
    RESOLUTIONS,
    TIME_STEPS,
    VISCOSITIES,
    build_candidate_matrix,
)


def test_full_experiment_matrix_contains_all_27_unique_combinations():
    candidates = build_candidate_matrix(27)
    assert len(candidates) == 27
    assert len(set(candidates)) == 27
    assert {item[0] for item in candidates} == set(RESOLUTIONS)
    assert {item[1] for item in candidates} == set(VISCOSITIES)
    assert {item[2] for item in candidates} == set(TIME_STEPS)


def test_partial_matrix_is_deterministic_unique_and_spans_dimensions():
    first = build_candidate_matrix(12)
    second = build_candidate_matrix(12)
    assert first == second
    assert len(first) == 12
    assert len(set(first)) == 12
    assert {item[0] for item in first} == set(RESOLUTIONS)
    assert {item[1] for item in first} == set(VISCOSITIES)
    assert {item[2] for item in first} == set(TIME_STEPS)


def test_single_candidate_uses_central_configuration():
    assert build_candidate_matrix(1) == [(16, 0.01, 0.00025)]


@pytest.mark.parametrize("value", [0, -1, 28])
def test_candidate_count_out_of_range_is_rejected(value):
    with pytest.raises(ValueError):
        build_candidate_matrix(value)


@pytest.mark.parametrize("value", [True, 1.5, "12", None])
def test_candidate_count_must_be_an_integer(value):
    with pytest.raises(TypeError):
        build_candidate_matrix(value)
