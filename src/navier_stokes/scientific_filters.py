"""Conservative finite-run numerical checks; no continuum theorem is certified."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np

VALID_STATUSES = {"PASS", "FAIL", "INCONCLUSIVE"}


@dataclass(frozen=True)
class FilterResult:
    name: str
    status: str
    value: object
    criterion: str

    def to_dict(self) -> dict:
        return asdict(self)


def _result(name: str, status: str, value: object, criterion: str) -> FilterResult:
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid filter status: {status}")
    return FilterResult(name, status, value, criterion)


def finite_values(values: object, name: str = "finite_values") -> FilterResult:
    ok = bool(np.all(np.isfinite(np.asarray(values))))
    return _result(name, "PASS" if ok else "FAIL", ok, "all values finite")


def complete_trajectory(completed: int, requested: int) -> FilterResult:
    if isinstance(completed, bool) or isinstance(requested, bool):
        raise TypeError("step counts must be integers")
    if int(completed) != completed or int(requested) != requested:
        raise ValueError("step counts must be integers")
    if completed < 0 or requested < 0:
        raise ValueError("step counts must be non-negative")
    ok = completed == requested
    return _result(
        "trajectory_complete",
        "PASS" if ok else "FAIL",
        {"completed": int(completed), "requested": int(requested)},
        "completed equals requested",
    )


def finite_ratio(numerator: float, denominator: float) -> FilterResult:
    numerator = float(numerator)
    denominator = float(denominator)
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return _result("finite_ratio", "FAIL", None, "finite inputs")
    if denominator == 0.0:
        return _result("finite_ratio", "INCONCLUSIVE", None, "non-zero denominator")
    ratio = numerator / denominator
    return _result(
        "finite_ratio",
        "PASS" if math.isfinite(ratio) else "FAIL",
        ratio,
        "finite ratio",
    )


def temporal_convergence(
    errors: Iterable[float],
    expected_order: float = 4.0,
    refinement: float = 2.0,
    resolution_floor: float | None = None,
) -> FilterResult:
    values = np.asarray(tuple(errors), dtype=np.float64)
    if values.shape != (2,):
        raise ValueError("two successive refinement errors are required")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        return _result(
            "temporal_convergence", "FAIL", values.tolist(), "finite non-negative errors"
        )
    if expected_order <= 0.0 or refinement <= 1.0:
        raise ValueError("invalid expected order or refinement factor")
    floor = (
        100.0 * np.finfo(float).eps
        if resolution_floor is None
        else float(resolution_floor)
    )
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError("resolution floor must be finite and non-negative")
    if np.any(values <= floor):
        return _result(
            "temporal_convergence",
            "INCONCLUSIVE",
            values.tolist(),
            "both errors must be resolved above the numerical floor",
        )
    order = math.log(float(values[0] / values[1]), refinement)
    passed = (
        values[1] < values[0]
        and expected_order - 0.75 <= order <= expected_order + 0.75
    )
    return _result(
        "temporal_convergence",
        "PASS" if passed else "FAIL",
        {"errors": values.tolist(), "observed_order": order},
        f"observed order near {expected_order}; errors decrease",
    )


def observed_order(errors: Iterable[float], refinement: float = 2.0) -> float:
    values = np.asarray(tuple(errors), dtype=np.float64)
    if (
        values.shape != (2,)
        or not np.all(np.isfinite(values))
        or np.any(values <= 0.0)
        or not math.isfinite(refinement)
        or refinement <= 1.0
    ):
        raise ValueError("two positive finite errors and refinement > 1 required")
    return math.log(float(values[0] / values[1]), refinement)


def spatial_convergence(
    errors: Iterable[float],
    refinement: float = 2.0,
    minimum_order: float = 1.0,
    resolution_floor: float | None = None,
) -> FilterResult:
    values = np.asarray(tuple(errors), dtype=np.float64)
    if values.shape != (2,):
        raise ValueError("three resolutions (two successive errors) are required")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        return _result(
            "spatial_convergence", "FAIL", values.tolist(), "finite non-negative errors"
        )
    floor = (
        100.0 * np.finfo(float).eps
        if resolution_floor is None
        else float(resolution_floor)
    )
    if np.any(values <= floor):
        return _result(
            "spatial_convergence",
            "INCONCLUSIVE",
            values.tolist(),
            "errors must be resolved above the numerical floor",
        )
    order = observed_order(values, refinement)
    passed = values[1] < values[0] and order >= minimum_order
    return _result(
        "spatial_convergence",
        "PASS" if passed else "FAIL",
        {"errors": values.tolist(), "observed_order": order},
        f"observed order >= {minimum_order}",
    )


def richardson_extrapolate(
    coarse: float, fine: float, refinement: float, order: float
) -> float:
    values = tuple(map(float, (coarse, fine, refinement, order)))
    if not all(map(math.isfinite, values)) or refinement <= 1.0 or order <= 0.0:
        raise ValueError("finite inputs, refinement > 1 and order > 0 required")
    return fine + (fine - coarse) / (refinement**order - 1.0)


def energy_balance(
    delta_energy: float,
    integrated_dissipation: float,
    relative_tolerance: float = 1e-5,
) -> FilterResult:
    delta_energy = float(delta_energy)
    integrated_dissipation = float(integrated_dissipation)
    tolerance = float(relative_tolerance)
    if (
        not all(map(math.isfinite, (delta_energy, integrated_dissipation, tolerance)))
        or tolerance <= 0.0
    ):
        return _result(
            "energy_balance",
            "FAIL",
            [delta_energy, integrated_dissipation, tolerance],
            "finite inputs and positive tolerance",
        )
    residual = delta_energy + integrated_dissipation
    scale = max(
        abs(delta_energy), abs(integrated_dissipation), np.finfo(float).tiny
    )
    relative = abs(residual) / scale
    return _result(
        "energy_balance",
        "PASS" if relative <= tolerance else "FAIL",
        {"residual": residual, "relative_residual": relative},
        f"relative residual <= {tolerance}",
    )


def divergence_bound(history: Iterable[float], tolerance: float) -> FilterResult:
    values = np.asarray(tuple(history), dtype=np.float64)
    if (
        values.size == 0
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
    ):
        return _result(
            "divergence_bound", "FAIL", "empty, negative or non-finite history",
            "finite non-negative full trajectory",
        )
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("positive finite tolerance required")
    peak = float(np.max(values))
    return _result(
        "divergence_bound",
        "PASS" if peak <= tolerance else "FAIL",
        peak,
        f"maximum divergence RMS <= {tolerance}",
    )


def dissipation_identity(
    dissipation: float,
    twice_nu_enstrophy: float,
    tolerance: float = 1e-8,
) -> FilterResult:
    first = float(dissipation)
    second = float(twice_nu_enstrophy)
    if not all(map(math.isfinite, (first, second))) or min(first, second) < 0.0:
        return _result(
            "dissipation_identity", "FAIL", [first, second],
            "finite non-negative quantities",
        )
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("positive finite tolerance required")
    scale = max(abs(first), abs(second), np.finfo(float).tiny)
    residual = abs(first - second) / scale
    return _result(
        "dissipation_identity",
        "PASS" if residual <= tolerance else "FAIL",
        residual,
        f"relative residual <= {tolerance}",
    )


def cfl_bound(history: Iterable[float], maximum: float) -> FilterResult:
    values = np.asarray(tuple(history), dtype=np.float64)
    if (
        values.size == 0
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
    ):
        return _result(
            "cfl_bound", "FAIL", "empty, negative or non-finite history",
            "finite non-negative CFL history",
        )
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("positive finite CFL maximum required")
    peak = float(np.max(values))
    return _result(
        "cfl_bound",
        "PASS" if peak <= maximum else "FAIL",
        peak,
        f"maximum CFL <= {maximum}",
    )


def nonnegative_dissipation(
    values: Iterable[float], tolerance: float = 0.0
) -> FilterResult:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return _result(
            "nonnegative_dissipation", "FAIL", "empty or non-finite",
            "finite non-negative values",
        )
    if not math.isfinite(tolerance):
        raise ValueError("finite tolerance required")
    ok = bool(np.all(array >= -abs(tolerance)))
    return _result(
        "nonnegative_dissipation",
        "PASS" if ok else "FAIL",
        float(np.min(array)),
        f"minimum >= {-abs(tolerance)}",
    )


def aliasing_tail_fraction(
    spectral_energy: np.ndarray, retained_fraction: float = 2.0 / 3.0
) -> float:
    energy = np.asarray(spectral_energy, dtype=np.float64)
    if (
        energy.ndim != 3
        or len(set(energy.shape)) != 1
        or not np.all(np.isfinite(energy))
        or np.any(energy < 0.0)
    ):
        raise ValueError("finite non-negative cubic spectral-energy array required")
    if not 0.0 < retained_fraction < 1.0:
        raise ValueError("retained_fraction must lie in (0,1)")
    n = energy.shape[0]
    modes = np.fft.fftfreq(n) * n
    mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
    cutoff = math.floor((n // 2) * retained_fraction)
    tail = (np.abs(mx) > cutoff) | (np.abs(my) > cutoff) | (np.abs(mz) > cutoff)
    total = float(np.sum(energy))
    return 0.0 if total == 0.0 else float(np.sum(energy[tail]) / total)


def nested_grid_difference(coarse: np.ndarray, fine: np.ndarray) -> float:
    coarse_array = np.asarray(coarse)
    fine_array = np.asarray(fine)
    if (
        fine_array.ndim != coarse_array.ndim
        or any(
            fine_array.shape[i] != 2 * coarse_array.shape[i]
            for i in range(coarse_array.ndim)
        )
    ):
        raise ValueError("fine grid must be twice the coarse grid in every dimension")
    if not np.all(np.isfinite(coarse_array)) or not np.all(np.isfinite(fine_array)):
        raise ValueError("grid fields must be finite")
    restricted = fine_array[tuple(slice(None, None, 2) for _ in range(fine_array.ndim))]
    denominator = max(float(np.linalg.norm(restricted)), np.finfo(float).tiny)
    return float(np.linalg.norm(coarse_array - restricted) / denominator)


def reproducibility_difference(
    first: np.ndarray, second: np.ndarray, tolerance: float = 1e-13
) -> FilterResult:
    first_array = np.asarray(first)
    second_array = np.asarray(second)
    if (
        first_array.shape != second_array.shape
        or not np.all(np.isfinite(first_array))
        or not np.all(np.isfinite(second_array))
    ):
        return _result(
            "reproducibility", "FAIL", "shape mismatch or non-finite",
            "equal finite arrays",
        )
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("finite non-negative tolerance required")
    denominator = max(float(np.linalg.norm(second_array)), np.finfo(float).tiny)
    difference = float(np.linalg.norm(first_array - second_array) / denominator)
    return _result(
        "reproducibility",
        "PASS" if difference <= tolerance else "FAIL",
        difference,
        f"relative difference <= {tolerance}",
    )


def perturbation_response(
    reference: np.ndarray, perturbed: np.ndarray, perturbation_norm: float
) -> FilterResult:
    reference_array = np.asarray(reference)
    perturbed_array = np.asarray(perturbed)
    if (
        reference_array.shape != perturbed_array.shape
        or not np.all(np.isfinite(reference_array))
        or not np.all(np.isfinite(perturbed_array))
    ):
        return _result(
            "perturbation_response", "FAIL", "invalid fields", "equal finite fields"
        )
    if not math.isfinite(perturbation_norm) or perturbation_norm <= 0.0:
        return _result(
            "perturbation_response", "INCONCLUSIVE", None,
            "positive finite input perturbation",
        )
    response = float(np.linalg.norm(perturbed_array - reference_array) / perturbation_norm)
    return _result(
        "perturbation_response",
        "PASS" if math.isfinite(response) else "FAIL",
        response,
        "finite response ratio; not a stability theorem",
    )


def at_least_three_resolutions(values: Iterable[int]) -> FilterResult:
    items = tuple(values)
    valid = (
        len(items) >= 3
        and all(isinstance(item, int) and not isinstance(item, bool) and item > 0
                for item in items)
        and all(right > left for left, right in pairwise(items))
    )
    return _result(
        "resolution_sequence",
        "PASS" if valid else "FAIL",
        list(items),
        "at least three strictly increasing positive integer resolutions",
    )


def aggregate_status(statuses: Iterable[str]) -> str:
    items = tuple(statuses)
    if not items or any(item not in VALID_STATUSES for item in items):
        raise ValueError("non-empty PASS/FAIL/INCONCLUSIVE statuses required")
    if "FAIL" in items:
        return "REJECTED"
    if "INCONCLUSIVE" in items:
        return "INCONCLUSIVE"
    return "VALIDATED_FINITE_BENCHMARK"
