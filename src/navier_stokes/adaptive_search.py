"""Deterministic adaptive parameter search for finite-grid experiments.

The optimizer ranks numerical outcomes to choose where to sample next. Its score is
an exploration heuristic only: it never changes scientific thresholds or PASS/FAIL
decisions. A fixed Halton exploration stream preserves coverage and reproducibility.
"""

from __future__ import annotations

from collections.abc import Sequence

from .experiment_plan import (
    RESOLUTIONS,
    TIME_STEPS,
    Candidate,
    _radical_inverse,
    candidate_at,
)

ALGORITHM_VERSION = "adaptive-elite-halton-v1"
WARMUP_CANDIDATES = 8
EXPLORATION_PERIOD = 4
ELITE_POOL_SIZE = 5
MIN_VISCOSITY = 1e-4
MAX_VISCOSITY = 1e-1


def candidate_score(result: dict) -> float:
    """Return a ranking score in [0, 1]; this is never a scientific acceptance gate."""
    total = max(0, int(result.get("checks_total", 0)))
    passed = max(0, min(total, int(result.get("checks_passed", 0))))
    ratio = passed / total if total else 0.0
    score = 0.85 * ratio
    if result.get("initial_audit_status") == "PASS":
        score += 0.10
    if result.get("verification_status") == "NUMERICALLY_CONVERGENT":
        score += 0.05
    return min(1.0, max(0.0, score))


def _candidate_key(candidate: Candidate) -> tuple[int, float, float]:
    n, viscosity, dt = candidate
    return n, round(float(viscosity), 12), float(dt)


def _clamp_index(value: int, choices: tuple) -> int:
    return max(0, min(len(choices) - 1, value))


def propose_candidate(index: int, history: Sequence[dict]) -> tuple[Candidate, dict]:
    """Propose a deterministic candidate using elite-neighbour exploitation + exploration.

    First eight samples and every fourth sample are low-discrepancy exploration.
    Other samples perturb a high-scoring historical candidate. Existing scientific
    filters remain the sole authority for acceptance.
    """
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise ValueError("candidate index must be a positive integer")

    used = {
        _candidate_key((int(item["n"]), float(item["nu"]), float(item["dt"])))
        for item in history
        if all(key in item for key in ("n", "nu", "dt"))
    }

    if index <= WARMUP_CANDIDATES:
        candidate = candidate_at(index)
        return candidate, {
            "algorithm": ALGORITHM_VERSION,
            "strategy": "HALTON_WARMUP",
            "parent_index": None,
            "parent_score": None,
            "ranking_only": True,
        }

    if index % EXPLORATION_PERIOD == 0 or not history:
        for offset in range(1000):
            candidate = candidate_at(index + offset * 31)
            if _candidate_key(candidate) not in used:
                return candidate, {
                    "algorithm": ALGORITHM_VERSION,
                    "strategy": "HALTON_EXPLORATION",
                    "parent_index": None,
                    "parent_score": None,
                    "ranking_only": True,
                }
        raise RuntimeError("Unable to find a unique Halton exploration candidate")

    ranked = sorted(
        (item for item in history if all(key in item for key in ("n", "nu", "dt"))),
        key=lambda item: (-candidate_score(item), int(item.get("index", 0))),
    )
    if not ranked:
        candidate = candidate_at(index)
        return candidate, {
            "algorithm": ALGORITHM_VERSION,
            "strategy": "HALTON_EXPLORATION",
            "parent_index": None,
            "parent_score": None,
            "ranking_only": True,
        }

    pool = ranked[: min(ELITE_POOL_SIZE, len(ranked))]
    for attempt in range(max(16, len(pool) * 4)):
        parent = pool[attempt % len(pool)]
        sample_index = index + attempt * 17
        n_position = RESOLUTIONS.index(int(parent["n"]))
        dt_position = TIME_STEPS.index(float(parent["dt"]))
        n_shift = int(_radical_inverse(sample_index, 2) * 3) - 1
        dt_shift = int(_radical_inverse(sample_index, 5) * 3) - 1
        n = RESOLUTIONS[_clamp_index(n_position + n_shift, RESOLUTIONS)]
        dt = TIME_STEPS[_clamp_index(dt_position + dt_shift, TIME_STEPS)]
        log_offset = (_radical_inverse(sample_index, 3) - 0.5) * 1.2
        viscosity = min(
            MAX_VISCOSITY,
            max(MIN_VISCOSITY, float(parent["nu"]) * (10.0 ** log_offset)),
        )
        candidate = (n, viscosity, dt)
        if _candidate_key(candidate) not in used:
            return candidate, {
                "algorithm": ALGORITHM_VERSION,
                "strategy": "ELITE_NEIGHBOUR",
                "parent_index": int(parent.get("index", 0)),
                "parent_score": candidate_score(parent),
                "ranking_only": True,
            }

    # If the local neighbourhood is exhausted, fall back to a reproducible
    # low-discrepancy point rather than repeating an experiment.
    for offset in range(1, 1001):
        candidate = candidate_at(index + offset * 31)
        if _candidate_key(candidate) not in used:
            return candidate, {
                "algorithm": ALGORITHM_VERSION,
                "strategy": "HALTON_FALLBACK",
                "parent_index": None,
                "parent_score": None,
                "ranking_only": True,
            }

    raise RuntimeError("Unable to propose a unique candidate after 1000 deterministic attempts")
