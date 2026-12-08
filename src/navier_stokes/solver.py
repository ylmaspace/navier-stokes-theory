"""Small periodic Fourier pseudo-spectral solver for 3D incompressible flow.

This is an exploratory numerical tool, not a validated CFD package or proof instrument.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def taylor_green_vortex(n: int, length: float = 2.0 * np.pi) -> FloatArray:
    """Return a smooth, divergence-free 3D Taylor-Green-type initial velocity."""
    if n < 4:
        raise ValueError("n must be at least 4")
    x = np.arange(n, dtype=float) * (length / n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)
    return np.stack((u, v, w)).astype(np.float64, copy=False)


@dataclass(frozen=True)
class Diagnostics:
    time: float
    kinetic_energy: float
    enstrophy: float
    max_vorticity: float
    divergence_rms: float
    cfl: float
    viscous_dissipation: float


class SpectralNavierStokes3D:
    """Periodic Fourier pseudo-spectral solver on [0,L)^3.

    Derivatives use Fourier differentiation; the quadratic advective term is
    evaluated in physical space and dealiased with a rectangular 2/3 mask.
    Time integration is classical explicit RK4 with a caller-selected fixed dt.
    """

    def __init__(self, n: int, viscosity: float, length: float = 2.0 * np.pi):
        if n < 4 or n % 2:
            raise ValueError("n must be an even integer >= 4")
        if viscosity <= 0.0:
            raise ValueError("viscosity must be positive")
        if length <= 0.0:
            raise ValueError("length must be positive")

        self.n = int(n)
        self.nu = float(viscosity)
        self.length = float(length)
        self.dx = self.length / self.n

        modes = np.fft.fftfreq(self.n, d=1.0 / self.n)
        mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
        factor = 2.0 * np.pi / self.length
        self.kx, self.ky, self.kz = mx * factor, my * factor, mz * factor
        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.inv_k2 = np.zeros_like(self.k2)
        nonzero = self.k2 > 0.0
        self.inv_k2[nonzero] = 1.0 / self.k2[nonzero]

        cutoff = self.n // 3
        self.dealias = (
            (np.abs(mx) <= cutoff)
            & (np.abs(my) <= cutoff)
            & (np.abs(mz) <= cutoff)
        )
        self.velocity_hat: ComplexArray | None = None

    def _project(self, velocity_hat: ComplexArray) -> ComplexArray:
        """Apply the Leray projection in Fourier space."""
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
        if velocity.shape != expected:
            raise ValueError(f"velocity must have shape {expected}, got {velocity.shape}")
        if not np.all(np.isfinite(velocity)):
            raise ValueError("velocity contains non-finite values")
        self.velocity_hat = np.fft.fftn(velocity, axes=(1, 2, 3))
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
        """Suggest a conservative explicit step from advective and viscous limits.

        This is a practical stability heuristic, not a rigorous error estimator.
        """
        if not 0.0 < cfl_target <= 1.0:
            raise ValueError("cfl_target must lie in (0, 1]")
        if not 0.0 < safety <= 1.0:
            raise ValueError("safety must lie in (0, 1]")
        if dt_max <= 0.0:
            raise ValueError("dt_max must be positive")

        u = self.velocity()
        speed_max = float(np.max(np.sqrt(np.sum(u * u, axis=0))))
        advective_limit = float("inf") if speed_max == 0.0 else cfl_target * self.dx / speed_max
        # RK4's negative-real-axis stability interval ends near -2.7853.
        diffusive_limit = safety * 2.785293563 / (self.nu * float(np.max(self.k2)))
        return min(float(dt_max), advective_limit, diffusive_limit)

    def step(self, dt: float) -> None:
        """Advance one RK4 step; the caller must choose a stable time step."""
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        u0 = self._require_state()
        k1 = self._rhs(u0)
        k2 = self._rhs(u0 + 0.5 * dt * k1)
        k3 = self._rhs(u0 + 0.5 * dt * k2)
        k4 = self._rhs(u0 + dt * k3)
        updated = u0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.velocity_hat = self._project(updated)
        self.velocity_hat *= self.dealias[None, :, :, :]

    def diagnostics(self, time: float, dt: float | None = None) -> Diagnostics:
        uhat = self._require_state()
        u = self.velocity()
        derivatives = [
            [np.fft.ifftn(1j * k * uhat[c]).real for k in (self.kx, self.ky, self.kz)]
            for c in range(3)
        ]
        omega_x = derivatives[2][1] - derivatives[1][2]
        omega_y = derivatives[0][2] - derivatives[2][0]
        omega_z = derivatives[1][0] - derivatives[0][1]
        omega_sq = omega_x**2 + omega_y**2 + omega_z**2
        energy = 0.5 * float(np.mean(np.sum(u * u, axis=0)))
        enstrophy = 0.5 * float(np.mean(omega_sq))
        max_vorticity = float(np.sqrt(np.max(omega_sq)))

        divergence_hat = (
            1j * self.kx * uhat[0] + 1j * self.ky * uhat[1] + 1j * self.kz * uhat[2]
        )
        divergence = np.fft.ifftn(divergence_hat).real
        divergence_rms = float(np.sqrt(np.mean(divergence**2)))
        speed_max = float(np.max(np.sqrt(np.sum(u * u, axis=0))))
        cfl = 0.0 if dt is None else speed_max * dt / self.dx
        gradient_sq_mean = sum(float(np.mean(d * d)) for component in derivatives for d in component)
        viscous_dissipation = self.nu * gradient_sq_mean

        return Diagnostics(
            time=float(time),
            kinetic_energy=energy,
            enstrophy=enstrophy,
            max_vorticity=max_vorticity,
            divergence_rms=divergence_rms,
            cfl=float(cfl),
            viscous_dissipation=float(viscous_dissipation),
        )
