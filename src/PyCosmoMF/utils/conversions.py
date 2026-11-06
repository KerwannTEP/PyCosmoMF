
"""Cosmological conversions between radius, mass and overdensity."""

import math

from ..constants import RHO_CRIT_0, OMEGA_M, DELTA_C


def R_to_M(R: float) -> float:
    """
    Convert a comoving spherical radius into enclosed total matter mass.

    Parameters
    ----------
    R : float
        Comoving radius in Mpc.

    Returns
    -------
    float
        Enclosed mass in solar masses.
    """
    if R <= 0.0:
        raise ValueError("R must be positive.")

    rho_m = RHO_CRIT_0 * OMEGA_M

    return (4.0 * math.pi / 3.0) * rho_m * R**3


def M_to_R(M: float) -> float:
    """
    Convert an enclosed total matter mass into a comoving spherical radius.

    Parameters
    ----------
    M : float
        Enclosed mass in solar masses.

    Returns
    -------
    float
        Comoving radius in Mpc.
    """
    if M <= 0.0:
        raise ValueError("M must be positive.")

    rho_m = RHO_CRIT_0 * OMEGA_M

    return (3.0 * M / (4.0 * math.pi * rho_m))**(1.0 / 3.0)


def deltaNL_to_deltaL(delta_nl: float) -> float:
    """
    Convert nonlinear overdensity into linearly extrapolated overdensity
    using a spherical-collapse fitting formula.

    Parameters
    ----------
    delta_nl : float
        Nonlinear overdensity, rho / rho_mean - 1.

    Returns
    -------
    float
        Linearly extrapolated overdensity.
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
