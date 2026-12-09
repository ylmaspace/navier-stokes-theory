import pytest

from navier_stokes.experiment_plan import (
    RESOLUTIONS,
    TIME_STEPS,
    build_candidate_matrix,
    candidate_at,
    iter_candidate_stream,
)


def test_halton_stream_is_deterministic_unique_and_extensible():
    first = list(iter_candidate_stream(100))
    second = list(iter_candidate_stream(100))
    assert first == second
    assert len(first) == 100
    assert len(set(first)) == 100
    assert {item[0] for item in first} == set(RESOLUTIONS)
    assert {item[2] for item in first} == set(TIME_STEPS)
    assert all(1e-4 <= item[1] < 1e-1 for item in first)


def test_stream_has_no_27_candidate_cap():
    candidates = build_candidate_matrix(40)
    assert len(candidates) == 40
    assert candidates[27] == candidate_at(28)


def test_candidate_at_is_reproducible_and_one_based():
    assert candidate_at(1) == next(iter_candidate_stream(1))
    with pytest.raises(ValueError):
        candidate_at(0)


@pytest.mark.parametrize("value", [0, -1])
def test_candidate_count_must_be_positive(value):
    with pytest.raises(ValueError):
        build_candidate_matrix(value)


@pytest.mark.parametrize("value", [True, 1.5, "12", None])
def test_candidate_count_must_be_an_integer(value):
    with pytest.raises(TypeError):
        build_candidate_matrix(value)
