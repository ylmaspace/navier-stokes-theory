"""Deterministic, balanced finite experiment plans for the desktop research lab."""

from __future__ import annotations

from itertools import product

Candidate = tuple[int, float, float]

RESOLUTIONS = (8, 16, 24)
VISCOSITIES = (0.005, 0.01, 0.02)
TIME_STEPS = (0.000125, 0.00025, 0.0005)


def build_candidate_matrix(max_candidates: int = 12) -> list[Candidate]:
    """Return a deterministic, evenly distributed sample of the 27-point grid.

    This is experiment scheduling, not mathematical optimization. For one
    requested candidate, the central grid point is selected rather than an
    arbitrary corner of parameter space.
    """
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int):
        raise TypeError("max_candidates must be an integer")
    full_grid = list(product(RESOLUTIONS, VISCOSITIES, TIME_STEPS))
    if not 1 <= max_candidates <= len(full_grid):
        raise ValueError(f"max_candidates must be between 1 and {len(full_grid)}")
    if max_candidates == 1:
        return [full_grid[len(full_grid) // 2]]
    last = len(full_grid) - 1
    indices = [round(index * last / (max_candidates - 1)) for index in range(max_candidates)]
    return [full_grid[index] for index in indices]
