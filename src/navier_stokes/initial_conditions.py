"""Reproducible smooth divergence-free initial data for unforced periodic studies."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .solver import FloatArray, taylor_green_vortex


def _validate_grid(n: int, length: float) -> tuple[int, float]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 4 or n % 2:
        raise ValueError("n must be an even integer >= 4")
    length = float(length)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("length must be finite and positive")
    return n, length


def abc_beltrami_vortex(
    n: int,
    length: float = 2.0 * math.pi,
    wave_number: int = 1,
    amplitudes: Sequence[float] = (1.0, 1.0, 1.0),
) -> FloatArray:
    """ABC Beltrami field: curl(u)=kappa*u; exact unforced viscous decay."""
    n, length = _validate_grid(n, length)
    if (
        isinstance(wave_number, bool)
        or not isinstance(wave_number, int)
        or wave_number < 1
        or wave_number > n // 3
    ):
        raise ValueError("wave_number must be an integer in [1, n//3]")
    try:
        values = tuple(amplitudes)
    except TypeError as exc:
        raise ValueError("amplitudes must contain exactly three real values") from exc
    if len(values) != 3:
        raise ValueError("amplitudes must contain exactly three real values")
    try:
        a, b, c = (float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("amplitudes must contain three real values") from exc
    if not all(math.isfinite(value) for value in (a, b, c)) or a == b == c == 0.0:
        raise ValueError("amplitudes must be finite and not all zero")

    x = np.arange(n, dtype=np.float64) * (length / n)
    phase = wave_number * (2.0 * math.pi / length) * x
    X, Y, Z = np.meshgrid(phase, phase, phase, indexing="ij")
    u = a * np.sin(Z) + c * np.cos(Y)
    v = b * np.sin(X) + a * np.cos(Z)
    w = c * np.sin(Y) + b * np.cos(X)
    return np.stack((u, v, w)).astype(np.float64, copy=False)


def random_solenoidal_vortex(
    n: int,
    seed: int = 0,
    length: float = 2.0 * math.pi,
    spectral_cutoff: float = 2.0,
    rms_amplitude: float = 1.0,
) -> FloatArray:
    """Create a seeded, smooth, mean-zero, spectrally projected velocity field."""
    n, length = _validate_grid(n, length)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    spectral_cutoff = float(spectral_cutoff)
    rms_amplitude = float(rms_amplitude)
    if not math.isfinite(spectral_cutoff) or spectral_cutoff <= 0.0:
        raise ValueError("spectral_cutoff must be finite and positive")
    if not math.isfinite(rms_amplitude) or rms_amplitude <= 0.0:
        raise ValueError("rms_amplitude must be finite and positive")

    rng = np.random.default_rng(seed)
    field = rng.standard_normal((3, n, n, n))
    spectrum = np.fft.fftn(field, axes=(1, 2, 3))

    modes = np.fft.fftfreq(n) * n
    mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
    factor = 2.0 * math.pi / length
    kx, ky, kz = factor * mx, factor * my, factor * mz
    k2 = kx * kx + ky * ky + kz * kz
    dot = kx * spectrum[0] + ky * spectrum[1] + kz * spectrum[2]
    nonzero = k2 > 0.0
    projected = spectrum.copy()
    projected[0, nonzero] -= (kx[nonzero] * dot[nonzero]) / k2[nonzero]
    projected[1, nonzero] -= (ky[nonzero] * dot[nonzero]) / k2[nonzero]
    projected[2, nonzero] -= (kz[nonzero] * dot[nonzero]) / k2[nonzero]

    cutoff = n // 3
    dealias = (np.abs(mx) <= cutoff) & (np.abs(my) <= cutoff) & (np.abs(mz) <= cutoff)
    radius = np.sqrt(mx * mx + my * my + mz * mz)
    smooth_filter = np.exp(-np.power(radius / spectral_cutoff, 4.0))
    projected *= (dealias * smooth_filter)[None, :, :, :]
    projected[:, 0, 0, 0] = 0.0

    result = np.fft.ifftn(projected, axes=(1, 2, 3)).real
    rms = float(np.sqrt(np.mean(np.sum(result * result, axis=0))))
    if not math.isfinite(rms) or rms <= np.finfo(float).tiny:
        raise FloatingPointError("random spectral field collapsed to zero or non-finite values")
    result *= rms_amplitude / rms
    return result.astype(np.float64, copy=False)


def make_initial_condition(
    name: str, n: int, seed: int = 0, length: float = 2.0 * math.pi
) -> FloatArray:
    """Construct one of the documented unforced periodic initial-data families."""
    if name == "taylor-green":
        return taylor_green_vortex(n, length)
    if name == "abc-beltrami":
        return abc_beltrami_vortex(n, length)
    if name == "random-solenoidal":
        return random_solenoidal_vortex(n, seed=seed, length=length)
    raise ValueError(
        "initial condition must be taylor-green, abc-beltrami or random-solenoidal"
    )
