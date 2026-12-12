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


def test_adaptive_search_is_reproducible_and_learns_from_ranked_history():
    from navier_stokes.adaptive_search import (
        ALGORITHM_VERSION,
        candidate_score,
        propose_candidate,
    )

    history = []
    for index in range(1, 9):
        n, nu, dt = candidate_at(index)
        history.append(
            {
                "index": index,
                "n": n,
                "nu": nu,
                "dt": dt,
                "checks_passed": 8 if index == 3 else 5,
                "checks_total": 10,
                "initial_audit_status": "PASS" if index == 3 else "FAIL",
                "verification_status": "NUMERICALLY_CONVERGENT" if index == 3 else "NOT_RUN",
            }
        )

    candidate_a, metadata_a = propose_candidate(9, history)
    candidate_b, metadata_b = propose_candidate(9, history)
    assert candidate_a == candidate_b
    assert metadata_a == metadata_b
    assert metadata_a["algorithm"] == ALGORITHM_VERSION
    assert metadata_a["strategy"] == "ELITE_NEIGHBOUR"
    assert metadata_a["parent_index"] == 3
    assert candidate_a not in {(item["n"], item["nu"], item["dt"]) for item in history}
    assert candidate_score(history[2]) > candidate_score(history[0])


def test_adaptive_search_keeps_a_fixed_exploration_fraction():
    from navier_stokes.adaptive_search import propose_candidate

    history = []
    for index in range(1, 12):
        n, nu, dt = candidate_at(index)
        history.append(
            {
                "index": index,
                "n": n,
                "nu": nu,
                "dt": dt,
                "checks_passed": 5,
                "checks_total": 10,
                "initial_audit_status": "FAIL",
                "verification_status": "NOT_RUN",
            }
        )
    candidate, metadata = propose_candidate(12, history)
    assert metadata["strategy"] == "HALTON_EXPLORATION"
    assert candidate not in {(item["n"], item["nu"], item["dt"]) for item in history}


def test_adaptive_score_is_only_a_ranking_and_never_accepts_a_candidate():
    from navier_stokes.adaptive_search import candidate_score

    assert 0.0 <= candidate_score(
        {
            "checks_passed": 10,
            "checks_total": 10,
            "initial_audit_status": "PASS",
            "verification_status": "NUMERICALLY_CONVERGENT",
        }
    ) <= 1.0
    assert candidate_score(
        {
            "checks_passed": 0,
            "checks_total": 10,
            "initial_audit_status": "FAIL",
            "verification_status": "NOT_RUN",
        }
    ) == 0.0
