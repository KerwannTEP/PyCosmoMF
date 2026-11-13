"""Shared types for halo-mass-function implementations."""

from typing import Protocol

from ..constants.cosmology import Cosmology


class _PowerSpectrumLike(Protocol):
    """Interface required from a halo-mass-function power-spectrum provider."""

    cosmology: Cosmology

    def sigma(self, R: float, z: float = 0.0) -> float:
        """Return the RMS density fluctuation at comoving radius ``R``."""
        ...

    def dsigma_dR(self, R: float, z: float = 0.0) -> float:
        """Return the radius derivative of the RMS density fluctuation."""
        ...
