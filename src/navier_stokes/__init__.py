"""CPU-first 3D incompressible Navier-Stokes research tools."""

from .initial_conditions import (
    abc_beltrami_vortex,
    make_initial_condition,
    random_solenoidal_vortex,
)
from .solver import SpectralNavierStokes3D, taylor_green_vortex

__all__ = [
    "SpectralNavierStokes3D",
    "taylor_green_vortex",
    "abc_beltrami_vortex",
    "random_solenoidal_vortex",
    "make_initial_condition",
]
__version__ = "0.4.0"
