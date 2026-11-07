import numpy as np
from scipy.special import erfc

from ..constants.cosmology import OMEGA_M, OMEGA_DE

def sigma_density(R: float) -> float:
    """
    RMS density fluctuation sigma(R) as a function of smoothing radius R.
    This is a fit of sigma(R) as calculated by CAMB using the data from Planck2018EE+BAO+SN.
    It matches CAMB with an maximum absolute error of 0.01.
    The interval of validity is [0.5 ckpc, 10 cGpc].

    Parameters
    ----------
    R : float
        Smoothing radius. Must be strictly positive. In units of comoving Mpc.

    Returns
    -------
    float
        RMS density fluctuation.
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
    Derivative of the RMS density fluctuation sigma(R) with respect to R.
    This is the derivative of the fit of sigma(R) as calculated by CAMB using the data from Planck2018EE+BAO+SN.
    The interval of validity is [0.5 ckpc, 10 cGpc].

    Parameters
    ----------
    R : float
        Smoothing radius in comoving Mpc. Must be strictly positive.

    Returns
    -------
    float
        d sigma / dR, in comoving Mpc^-1.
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


def growth_suppression(z):
    """Growth suppression factor in a matter + Lambda cosmology."""

    Om_z = OMEGA_M * (1.0 + z)**3 / (
        OMEGA_M * (1.0 + z)**3 + OMEGA_DE
    )

    Ode_z = OMEGA_DE / (
        OMEGA_M * (1.0 + z)**3 + OMEGA_DE
    )

    return (
        5.0 / (2.0 * (1.0 + z))
        * Om_z
        / (
            Om_z**(4.0 / 7.0)
            - Ode_z
            + (1.0 + Om_z / 2.0) * (1.0 + Ode_z / 70.0)
        )
    )


def growth_factor(z):
    """Linear growth factor normalized to D(0) = 1."""

    return growth_suppression(z) / growth_suppression(0.0)
