"""Deterministic low-discrepancy exploration of a configurable parameter space.

This module generates numerical experiment configurations, not mathematical
conjectures or proofs. The sequence is deterministic and can be extended to any
requested finite budget, or consumed until the user stops the engine.
"""

from __future__ import annotations

from collections.abc import Iterator

Candidate = tuple[int, float, float]

# Spatial/time choices keep the default CPU plan practical. Viscosity is sampled
# continuously on a logarithmic scale rather than from a tiny fixed grid.
RESOLUTIONS = (8, 12, 16, 24, 32)
TIME_STEPS = (0.000125, 0.00025, 0.0005)


def _radical_inverse(index: int, base: int) -> float:
    value = 0.0
    factor = 1.0 / base
    while index:
        index, digit = divmod(index, base)
        value += digit * factor
        factor /= base
    return value


def candidate_at(index: int) -> Candidate:
    """Return one reproducible Halton-sequence candidate (1-based index)."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise ValueError("candidate index must be a positive integer")
    resolution_sample = _radical_inverse(index, 2)
    viscosity_sample = _radical_inverse(index, 3)
    timestep_sample = _radical_inverse(index, 5)
    resolution_index = min(int(resolution_sample * len(RESOLUTIONS)), len(RESOLUTIONS) - 1)
    timestep_index = min(int(timestep_sample * len(TIME_STEPS)), len(TIME_STEPS) - 1)
    viscosity = 10.0 ** (-4.0 + 3.0 * viscosity_sample)
    return RESOLUTIONS[resolution_index], viscosity, TIME_STEPS[timestep_index]


def iter_candidate_stream(count: int | None = 100) -> Iterator[Candidate]:
    """Yield a deterministic, extendable candidate stream.

    count=None creates a stream that continues until its consumer stops it.
    No finite computation budget is implied by the generator itself.
    """
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be a positive integer or None")
        if count < 1:
            raise ValueError("count must be positive, or None for run-until-stopped")
    index = 1
    while count is None or index <= count:
        yield candidate_at(index)
        index += 1


def build_candidate_matrix(max_candidates: int = 12) -> list[Candidate]:
    """Build a finite candidate matrix with strict budget validation."""
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int):
        raise TypeError("max_candidates must be a positive integer")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")

    return list(iter_candidate_stream(max_candidates))
