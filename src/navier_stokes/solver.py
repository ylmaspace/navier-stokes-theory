"""Periodic Fourier pseudo-spectral solver for 3D incompressible flow.

Research/teaching implementation. It is not validated production CFD software
and cannot prove a theorem about the continuum Navier-Stokes equations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def _finite_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def taylor_green_vortex(n: int, length: float = 2.0 * math.pi) -> FloatArray:
    """Smooth divergence-free Taylor-Green initial data on a periodic cube."""
    if isinstance(n, bool) or int(n) != n or n < 4:
        raise ValueError("n must be an integer >= 4")
    length = _finite_positive("length", length)
    x = np.arange(int(n), dtype=np.float64) * (length / int(n))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z)
    return np.stack((u, v, np.zeros_like(u))).astype(np.float64, copy=False)


@dataclass(frozen=True)
class Diagnostics:
    time: float
    kinetic_energy: float
    enstrophy: float
    max_vorticity: float
    divergence_rms: float
    cfl: float
    viscous_dissipation: float
    vorticity_stretching: float
    enstrophy_dissipation: float
    enstrophy_balance_rate: float


class SpectralNavierStokes3D:
    """Periodic Fourier pseudo-spectral solver on [0,L)^3.

    The quadratic advective term is evaluated in physical space and dealiased
    with a rectangular 2/3 mask. The Leray projector enforces incompressibility.
    Time integration is classical explicit RK4; step stability remains the
    caller's responsibility. The adaptive-step helper is only a heuristic.
    """

    def __init__(self, n: int, viscosity: float, length: float = 2.0 * math.pi):
        if isinstance(n, bool) or int(n) != n or n < 4 or int(n) % 2:
            raise ValueError("n must be an even integer >= 4")
        self.n = int(n)
        self.nu = _finite_positive("viscosity", viscosity)
        self.length = _finite_positive("length", length)
        self.dx = self.length / self.n

        modes = np.fft.fftfreq(self.n, d=1.0 / self.n)
        mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
        factor = 2.0 * math.pi / self.length
        self.kx, self.ky, self.kz = mx * factor, my * factor, mz * factor
        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.inv_k2 = np.zeros_like(self.k2)
        nonzero = self.k2 > 0.0
        self.inv_k2[nonzero] = 1.0 / self.k2[nonzero]

        cutoff = self.n // 3
        self.dealias = (np.abs(mx) <= cutoff) & (np.abs(my) <= cutoff) & (np.abs(mz) <= cutoff)
        self.velocity_hat: ComplexArray | None = None

    def _project(self, velocity_hat: ComplexArray) -> ComplexArray:
        """Apply the Fourier-space Leray projection."""
        dot = self.kx * velocity_hat[0] + self.ky * velocity_hat[1] + self.kz * velocity_hat[2]
        projected = velocity_hat.copy()
        projected[0] -= self.kx * dot * self.inv_k2
        projected[1] -= self.ky * dot * self.inv_k2
        projected[2] -= self.kz * dot * self.inv_k2
        return projected

    def _rhs(self, velocity_hat: ComplexArray) -> ComplexArray:
        velocity = np.fft.ifftn(velocity_hat, axes=(1, 2, 3)).real
        wave_numbers = (self.kx, self.ky, self.kz)
        advective = np.zeros_like(velocity)
        for component in range(3):
            for direction in range(3):
                derivative_hat = 1j * wave_numbers[direction] * velocity_hat[component]
                derivative = np.fft.ifftn(derivative_hat).real
                advective[component] += velocity[direction] * derivative

        nonlinear_hat = np.fft.fftn(advective, axes=(1, 2, 3))
        nonlinear_hat *= self.dealias[None, :, :, :]
        nonlinear_hat = self._project(nonlinear_hat)
        rhs = -nonlinear_hat - self.nu * self.k2[None, :, :, :] * velocity_hat
        rhs *= self.dealias[None, :, :, :]
        return rhs

    def set_velocity(self, velocity: FloatArray) -> None:
        expected = (3, self.n, self.n, self.n)
        array = np.asarray(velocity)
        if array.shape != expected:
            raise ValueError(f"velocity must have shape {expected}, got {array.shape}")
        if np.iscomplexobj(array):
            raise ValueError("velocity must be real-valued")
        if not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
            raise ValueError("velocity must contain only finite real numbers")
        self.velocity_hat = np.fft.fftn(np.asarray(array, dtype=np.float64), axes=(1, 2, 3))
        self.velocity_hat = self._project(self.velocity_hat)
        self.velocity_hat *= self.dealias[None, :, :, :]

    def _require_state(self) -> ComplexArray:
        if self.velocity_hat is None:
            raise RuntimeError("set_velocity must be called before stepping or diagnostics")
        return self.velocity_hat

    def velocity(self) -> FloatArray:
        """Return the real-space velocity field."""
        return np.fft.ifftn(self._require_state(), axes=(1, 2, 3)).real

    def suggest_dt(
        self, cfl_target: float = 0.4, safety: float = 0.8, dt_max: float = 1.0e-2
    ) -> float:
        """Suggest a conservative explicit step; this is not an error bound."""
        cfl_target = float(cfl_target)
        safety = float(safety)
        dt_max = _finite_positive("dt_max", dt_max)
        if not math.isfinite(cfl_target) or not 0.0 < cfl_target <= 1.0:
            raise ValueError("cfl_target must lie in (0, 1]")
        if not math.isfinite(safety) or not 0.0 < safety <= 1.0:
            raise ValueError("safety must lie in (0, 1]")

        u = self.velocity()
        # L1 speed gives a conservative multidimensional advective rate.
        advective_rate = float(np.max(np.sum(np.abs(u), axis=0))) / self.dx
        advective_limit = float("inf") if advective_rate == 0.0 else cfl_target / advective_rate
        # RK4's negative-real-axis stability interval ends near -2.7853.
        max_k2 = float(np.max(self.k2[self.dealias]))
        diffusive_limit = (
            float("inf") if max_k2 == 0.0 else safety * 2.785293563 / (self.nu * max_k2)
        )
        return min(dt_max, advective_limit, diffusive_limit)

    def step(self, dt: float) -> None:
        """Advance one RK4 step with a finite positive time increment."""
        dt = _finite_positive("dt", dt)
        u0 = self._require_state()
        k1 = self._rhs(u0)
        if not np.all(np.isfinite(k1)):
            raise FloatingPointError("non-finite RK4 stage k1")
        stage2 = u0 + 0.5 * dt * k1
        if not np.all(np.isfinite(stage2)):
            raise FloatingPointError("non-finite RK4 intermediate state stage2")
        k2 = self._rhs(stage2)
        if not np.all(np.isfinite(k2)):
            raise FloatingPointError("non-finite RK4 stage k2")
        stage3 = u0 + 0.5 * dt * k2
        if not np.all(np.isfinite(stage3)):
            raise FloatingPointError("non-finite RK4 intermediate state stage3")
        k3 = self._rhs(stage3)
        if not np.all(np.isfinite(k3)):
            raise FloatingPointError("non-finite RK4 stage k3")
        stage4 = u0 + dt * k3
        if not np.all(np.isfinite(stage4)):
            raise FloatingPointError("non-finite RK4 intermediate state stage4")
        k4 = self._rhs(stage4)
        if not np.all(np.isfinite(k4)):
            raise FloatingPointError("non-finite RK4 stage k4")
        updated = u0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(updated)):
            raise FloatingPointError("non-finite RK4 updated state")
        projected = self._project(updated)
        projected *= self.dealias[None, :, :, :]
        if not np.all(np.isfinite(projected)):
            raise FloatingPointError("non-finite projected RK4 state")
        self.velocity_hat = projected

    def diagnostics(self, time: float, dt: float | None = None) -> Diagnostics:
        time = float(time)
        if not math.isfinite(time):
            raise ValueError("time must be finite")
        if dt is not None:
            dt = _finite_positive("dt", dt)

        uhat = self._require_state()
        u = self.velocity()
        wave_numbers = (self.kx, self.ky, self.kz)
        gradient = [
            [np.fft.ifftn(1j * wave_numbers[j] * uhat[i]).real for j in range(3)]
            for i in range(3)
        ]
        omega_hat = np.stack(
            (
                1j * (self.ky * uhat[2] - self.kz * uhat[1]),
                1j * (self.kz * uhat[0] - self.kx * uhat[2]),
                1j * (self.kx * uhat[1] - self.ky * uhat[0]),
            )
        )
        omega = np.fft.ifftn(omega_hat, axes=(1, 2, 3)).real
        omega_sq = np.sum(omega * omega, axis=0)
        energy = 0.5 * float(np.mean(np.sum(u * u, axis=0)))
        enstrophy = 0.5 * float(np.mean(omega_sq))
        max_vorticity = float(np.sqrt(np.max(omega_sq)))

        divergence_hat = (
            1j * self.kx * uhat[0] + 1j * self.ky * uhat[1] + 1j * self.kz * uhat[2]
        )
        divergence = np.fft.ifftn(divergence_hat).real
        divergence_rms = float(np.sqrt(np.mean(divergence**2)))
        advective_rate = float(np.max(np.sum(np.abs(u), axis=0))) / self.dx
        cfl = 0.0 if dt is None else advective_rate * dt

        gradient_sq_mean = sum(
            float(np.mean(component_derivative**2))
            for component in gradient
            for component_derivative in component
        )
        viscous_dissipation = self.nu * gradient_sq_mean

        # (1/2) d_t <|omega|^2> = <omega . S omega> - nu <|grad omega|^2>.
        stretching_density = np.zeros_like(omega[0])
        for i in range(3):
            for j in range(3):
                strain_ij = 0.5 * (gradient[i][j] + gradient[j][i])
                stretching_density += omega[i] * strain_ij * omega[j]
        vorticity_stretching = float(np.mean(stretching_density))

        omega_gradient_sq_mean = 0.0
        for component in range(3):
            for wave_number in wave_numbers:
                derivative = np.fft.ifftn(
                    1j * wave_number * omega_hat[component]
                ).real
                omega_gradient_sq_mean += float(np.mean(derivative**2))
        enstrophy_dissipation = self.nu * omega_gradient_sq_mean
        enstrophy_balance_rate = vorticity_stretching - enstrophy_dissipation

        values = (
            energy, enstrophy, max_vorticity, divergence_rms, cfl,
            viscous_dissipation, vorticity_stretching,
            enstrophy_dissipation, enstrophy_balance_rate,
        )
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError("non-finite diagnostic value detected")

        return Diagnostics(
            time=time,
            kinetic_energy=energy,
            enstrophy=enstrophy,
            max_vorticity=max_vorticity,
            divergence_rms=divergence_rms,
            cfl=float(cfl),
            viscous_dissipation=float(viscous_dissipation),
            vorticity_stretching=vorticity_stretching,
            enstrophy_dissipation=float(enstrophy_dissipation),
            enstrophy_balance_rate=float(enstrophy_balance_rate),
        )

    def spectral_energy_bands(self) -> dict[str, float]:
        """Return finite-grid kinetic-energy fractions in radial Fourier bands."""
        uhat = self._require_state()
        spectral_energy = np.sum(np.abs(uhat) ** 2, axis=0)
        total = float(np.sum(spectral_energy))
        if not math.isfinite(total):
            raise FloatingPointError("non-finite spectral energy")
        if total == 0.0:
            return {"low": 0.0, "middle": 0.0, "high": 0.0}

        modes = np.fft.fftfreq(self.n) * self.n
        mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
        radius = np.sqrt(mx * mx + my * my + mz * mz)
        low_edge = self.n / 6.0
        middle_edge = self.n / 3.0
        low = float(np.sum(spectral_energy[radius <= low_edge]) / total)
        middle = float(
            np.sum(spectral_energy[(radius > low_edge) & (radius <= middle_edge)]) / total
        )
        high = float(np.sum(spectral_energy[radius > middle_edge]) / total)
        return {"low": low, "middle": middle, "high": high}
