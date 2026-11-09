from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from ..constants.cosmology import Cosmology, PLANCK2018


def sigma_density(R: float) -> float:
    """
    Evaluate the Planck 2018 RMS density fluctuation ``sigma(R)``.

    This fit reproduces CAMB results for Planck 2018 EE+BAO+SN with a maximum
    absolute error of 0.01 over the comoving-radius interval from 0.5 kpc to
    10 Gpc. It is specific to the ``PLANCK2018`` cosmology.

    Parameters
    ----------
    R : float
        Comoving smoothing radius in Mpc. Must be strictly positive.

    Returns
    -------
    float
        RMS density fluctuation at ``R``.

    Raises
    ------
    ValueError
        If ``R`` is not strictly positive.
    """

    if R <= 0.0:
        raise ValueError("R must be positive.")

    logR = np.log(R)

    return (
        logR * 0.12522821
        - 3.695586 * erfc(
            (logR - 3.5891697) * (-0.44718143)
        )
        + 0.10431014 * erfc(logR + 4.0730376)
        + 0.1571012 * erfc(logR + 8.748899)
        + 7.8797746
    ) * erfc((logR + 3.5455117) / 5.562777)


def dsigma_density_dR(R: float) -> float:
    """
    Evaluate the radius derivative of the Planck 2018 RMS fluctuation fit.

    The fit reproduces CAMB results for Planck 2018 EE+BAO+SN over the
    comoving-radius interval from 0.5 kpc to 10 Gpc.

    Parameters
    ----------
    R : float
        Comoving smoothing radius in Mpc. Must be strictly positive.

    Returns
    -------
    float
        Derivative ``d sigma / dR`` in inverse Mpc.

    Raises
    ------
    ValueError
        If ``R`` is not strictly positive.
    """

    if R <= 0.0:
        raise ValueError("R must be positive.")

    logR = np.log(R)
    c = 2.0 / np.sqrt(np.pi)

    a = (logR - 3.5891697) * (-0.44718143)
    b = logR + 4.0730376
    c_arg = logR + 8.748899
    d = (logR + 3.5455117) / 5.562777

    A = (
        logR * 0.12522821
        - 3.695586 * erfc(a)
        + 0.10431014 * erfc(b)
        + 0.1571012 * erfc(c_arg)
        + 7.8797746
    )

    dA_dlogR = (
        0.12522821
        - 3.695586 * c * 0.44718143 * np.exp(-a**2)
        - 0.10431014 * c * np.exp(-b**2)
        - 0.1571012 * c * np.exp(-c_arg**2)
    )

    B = erfc(d)

    dB_dlogR = (
        -c / 5.562777 * np.exp(-d**2)
    )

    return (dA_dlogR * B + A * dB_dlogR) / R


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


@dataclass(frozen=True)
class Planck2018Fit:
    """
    Density-fluctuation provider backed by the Planck 2018 CAMB fit.

    Provides the ``cosmology``, ``sigma``, ``dsigma_dR``, and ``growth_factor``
    interface. The fit is specific to ``PLANCK2018``.
    """

    cosmology = PLANCK2018

    def sigma(self, R: float) -> float:
        """Evaluate the RMS density fluctuation at comoving radius ``R`` in Mpc."""
        return sigma_density(R)

    def dsigma_dR(self, R: float) -> float:
        """Evaluate ``d sigma / dR`` at ``R``, in inverse Mpc."""
        return dsigma_density_dR(R)

    def growth_factor(self, z):
        """Evaluate the normalized linear growth factor at redshift ``z``."""
        return self.cosmology.growth_factor(z)


PLANCK2018_FIT = Planck2018Fit()
