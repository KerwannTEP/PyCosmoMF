"""Cosmological conversions between radius, mass and overdensity."""

import math

from ..constants import Cosmology, PLANCK2018, DELTA_C


def R_to_M(R: float, cosmology: Cosmology = PLANCK2018) -> float:
    """
    Convert a comoving spherical radius into enclosed total matter mass.

    Parameters
    ----------
    R : float
        Comoving radius in Mpc.
    cosmology : Cosmology, default=PLANCK2018
        Background cosmology, which sets the mean matter density.

    Returns
    -------
    float
        Enclosed mass in solar masses.

    Raises
    ------
    ValueError
        If ``R`` is not strictly positive.
    """
    if R <= 0.0:
        raise ValueError("R must be positive.")

    return (4.0 * math.pi / 3.0) * cosmology.rho_m_0 * R**3


def M_to_R(M: float, cosmology: Cosmology = PLANCK2018) -> float:
    """
    Convert an enclosed total matter mass into a comoving spherical radius.

    Parameters
    ----------
    M : float
        Enclosed mass in solar masses.
    cosmology : Cosmology, default=PLANCK2018
        Background cosmology, which sets the mean matter density.

    Returns
    -------
    float
        Comoving radius in Mpc.

    Raises
    ------
    ValueError
        If ``M`` is not strictly positive.
    """
    if M <= 0.0:
        raise ValueError("M must be positive.")

    return (3.0 * M / (4.0 * math.pi * cosmology.rho_m_0))**(1.0 / 3.0)


def deltaNL_to_deltaL(delta_nl: float) -> float:
    """
    Convert nonlinear overdensity into linearly extrapolated overdensity
    using a spherical-collapse fitting formula (Mo & White 1996).

    Parameters
    ----------
    delta_nl : float
        Nonlinear overdensity, rho / rho_mean - 1.

    Returns
    -------
    float
        Linearly extrapolated overdensity.

    Raises
    ------
    ValueError
        If ``delta_nl`` is less than or equal to -1.
    """
    if delta_nl <= -1.0:
        raise ValueError("delta_nl must be greater than -1.")

    return (
        DELTA_C
        - 1.35 / (1.0 + delta_nl)**(2.0 / 3.0)
        - 1.12431 / (1.0 + delta_nl)**0.5
        + 0.78785 / (1.0 + delta_nl)**0.58661
    )


__all__ = [
    "R_to_M",
    "M_to_R",
    "deltaNL_to_deltaL",
]
