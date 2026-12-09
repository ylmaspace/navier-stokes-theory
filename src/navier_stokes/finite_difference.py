"""Independent periodic finite-difference reference solver.

This is a deliberately separate numerical path from the Fourier pseudo-spectral
production solver: spatial derivatives are second-order centered differences,
and time integration is Heun RK2. FFT is used only to solve the discrete pressure
Poisson equation. It is a cross-check for finite benchmark trajectories, not a
validated general-purpose CFD package or a continuum proof.
"""

from __future__ import annotations

import math

import numpy as np


class PeriodicFiniteDifference3D:
    """Second-order periodic incompressible Navier-Stokes reference integrator."""

    def __init__(self, n: int, viscosity: float, length: float = 2.0 * math.pi):
        if isinstance(n, bool) or int(n) != n or n < 8:
            raise ValueError("n must be an integer >= 8")
        if not math.isfinite(viscosity) or viscosity <= 0.0:
            raise ValueError("viscosity must be finite and positive")
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError("length must be finite and positive")
        self.n = int(n)
        self.nu = float(viscosity)
        self.length = float(length)
        self.h = self.length / self.n
        theta = 2.0 * math.pi * np.fft.fftfreq(self.n)
        symbol = np.sin(theta) / self.h
        sx, sy, sz = np.meshgrid(symbol, symbol, symbol, indexing="ij")
        self._div_grad_symbol = -(sx * sx + sy * sy + sz * sz)
        self._symbols = (sx, sy, sz)
        self._velocity: np.ndarray | None = None

    def _derivative(self, field: np.ndarray, axis: int) -> np.ndarray:
        return (np.roll(field, -1, axis=axis) - np.roll(field, 1, axis=axis)) / (2.0 * self.h)

    def _laplacian(self, field: np.ndarray) -> np.ndarray:
        result = np.zeros_like(field)
        for axis in range(3):
            result += (
                np.roll(field, -1, axis=axis) - 2.0 * field + np.roll(field, 1, axis=axis)
            ) / (self.h * self.h)
        return result

    def _divergence(self, velocity: np.ndarray) -> np.ndarray:
        return sum(self._derivative(velocity[i], i) for i in range(3))

    def _project(self, velocity: np.ndarray) -> np.ndarray:
        divergence_hat = np.fft.fftn(self._divergence(velocity))
        pressure_hat = np.zeros_like(divergence_hat)
        nonzero = np.abs(self._div_grad_symbol) > 1e-14
        pressure_hat[nonzero] = divergence_hat[nonzero] / self._div_grad_symbol[nonzero]
        pressure = np.fft.ifftn(pressure_hat).real
        projected = velocity.copy()
        for component in range(3):
            projected[component] -= self._derivative(pressure, component)
        return projected

    def set_velocity(self, velocity: np.ndarray) -> None:
        array = np.asarray(velocity, dtype=np.float64)
        expected = (3, self.n, self.n, self.n)
        if array.shape != expected or not np.all(np.isfinite(array)):
            raise ValueError(f"velocity must be finite with shape {expected}")
        self._velocity = self._project(array)

    def velocity(self) -> np.ndarray:
        if self._velocity is None:
            raise RuntimeError("set_velocity must be called first")
        return self._velocity.copy()

    def _rhs(self, velocity: np.ndarray) -> np.ndarray:
        advective = np.zeros_like(velocity)
        for component in range(3):
            for direction in range(3):
                advective[component] += velocity[direction] * self._derivative(
                    velocity[component], direction
                )
        rhs = -advective + self.nu * np.stack(
            [self._laplacian(velocity[component]) for component in range(3)]
        )
        return self._project(rhs)

    def step(self, dt: float) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self._velocity is None:
            raise RuntimeError("set_velocity must be called first")
        initial = self._velocity
        first = self._rhs(initial)
        if not np.all(np.isfinite(first)):
            raise FloatingPointError("non-finite Heun RK2 first stage")
        stage = self._project(initial + dt * first)
        if not np.all(np.isfinite(stage)):
            raise FloatingPointError("non-finite Heun RK2 intermediate state")
        second = self._rhs(stage)
        if not np.all(np.isfinite(second)):
            raise FloatingPointError("non-finite Heun RK2 second stage")
        updated = self._project(initial + 0.5 * dt * (first + second))
        if not np.all(np.isfinite(updated)):
            raise FloatingPointError("non-finite Heun RK2 updated state")
        self._velocity = updated

    def diagnostics(self) -> dict[str, float | bool]:
        velocity = self.velocity()
        divergence = self._divergence(velocity)
        return {
            "finite": bool(np.all(np.isfinite(velocity))),
            "divergence_rms": float(np.sqrt(np.mean(divergence * divergence))),
            "kinetic_energy": 0.5 * float(np.mean(np.sum(velocity * velocity, axis=0))),
        }
