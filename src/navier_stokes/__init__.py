"""CPU-first 3D incompressible Navier-Stokes research tools."""

from .solver import SpectralNavierStokes3D, taylor_green_vortex

__all__ = ["SpectralNavierStokes3D", "taylor_green_vortex"]
__version__ = "0.1.0"
