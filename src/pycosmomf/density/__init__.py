"""Density fluctuations and linear power-spectrum calculations."""

from ..constants import PLANCK2018, Cosmology
from .density_fluctuations_camb import CAMBPowerSpectrum
from .density_fluctuations_eisentein1998 import EH98PowerSpectrum
from .density_fluctuations_planck2018_camb import (
    PLANCK2018_CAMB_SIGMA_FIT,
    Planck2018CAMBSigmaFit,
)

DEFAULT_POWER_SPECTRUM = EH98PowerSpectrum(PLANCK2018)


def sigma_density(R: float) -> float:
    """Evaluate the default Planck 2018 Eisenstein-Hu ``sigma(R)``."""
    return DEFAULT_POWER_SPECTRUM.sigma(R)


def dsigma_density_dR(R: float) -> float:
    """Evaluate ``d sigma / dR`` for the default Planck 2018 spectrum."""
    return DEFAULT_POWER_SPECTRUM.dsigma_dR(R)


def growth_factor(z, cosmology: Cosmology = PLANCK2018):
    """
    Evaluate the linear growth factor normalized to ``D(0) = 1``.

    Parameters
    ----------
    z : float or array-like
        Redshift at which to evaluate the growth factor.
    cosmology : Cosmology, default=PLANCK2018
        Cosmology used in the growth calculation.

    Returns
    -------
    float or numpy.ndarray
        Linear growth factor at ``z``.
    """
    return cosmology.growth_factor(z)


__all__ = [
    "DEFAULT_POWER_SPECTRUM",
    "PLANCK2018_CAMB_SIGMA_FIT",
    "CAMBPowerSpectrum",
    "EH98PowerSpectrum",
    "Planck2018CAMBSigmaFit",
    "dsigma_density_dR",
    "growth_factor",
    "sigma_density",
]