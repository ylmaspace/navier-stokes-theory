"""Small, testable integral diagnostics for finite numerical trajectories."""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def trapezoid_integral(times: Iterable[float], values: Iterable[float]) -> float:
    """Composite trapezoidal integral on a strictly increasing sampled time grid."""
    t = np.asarray(tuple(times), dtype=np.float64)
    y = np.asarray(tuple(values), dtype=np.float64)
    if t.ndim != 1 or y.ndim != 1 or t.size != y.size or t.size < 2:
        raise ValueError("times and values must be equal-length 1D arrays with at least two points")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("times and values must be finite")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing")
    result = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))
    if not math.isfinite(result):
        raise FloatingPointError("non-finite trapezoidal integral")
    return result


def enstrophy_budget(
    times: Iterable[float],
    enstrophy: Iterable[float],
    stretching: Iterable[float],
    dissipation: Iterable[float],
) -> dict[str, float]:
    """Evaluate the sampled identity ΔZ = ∫stretching - ∫dissipation + residual."""
    t = np.asarray(tuple(times), dtype=np.float64)
    z = np.asarray(tuple(enstrophy), dtype=np.float64)
    p = np.asarray(tuple(stretching), dtype=np.float64)
    d = np.asarray(tuple(dissipation), dtype=np.float64)
    if (
        t.ndim != 1
        or any(array.ndim != 1 or array.shape != t.shape for array in (z, p, d))
        or t.size < 2
    ):
        raise ValueError("all budget histories must be equal-length 1D arrays")
    if not all(np.all(np.isfinite(array)) for array in (t, z, p, d)):
        raise ValueError("all budget histories must be finite")
    if np.any(np.diff(t) <= 0.0) or np.any(z < 0.0) or np.any(d < 0.0):
        raise ValueError("times must increase; enstrophy and dissipation must be non-negative")

    production_integral = trapezoid_integral(t, p)
    dissipation_integral = trapezoid_integral(t, d)
    delta = float(z[-1] - z[0])
    residual = delta - production_integral + dissipation_integral
    scale = max(
        abs(delta),
        abs(production_integral),
        abs(dissipation_integral),
        np.finfo(float).tiny,
    )
    return {
        "initial_enstrophy": float(z[0]),
        "final_enstrophy": float(z[-1]),
        "delta_enstrophy": delta,
        "integrated_stretching": production_integral,
        "integrated_enstrophy_dissipation": dissipation_integral,
        "residual": residual,
        "relative_residual": abs(residual) / scale,
    }
