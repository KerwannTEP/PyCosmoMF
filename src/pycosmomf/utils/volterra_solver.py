from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from ..constants.cosmology import PLANCK2018, Cosmology


class _BarrierLike(Protocol):
    """Barrier interface required by the Volterra solver."""

    def __call__(self, S: float) -> float:
        ...

    def derivative(self, S: float) -> float:
        ...


def _P(delta: float, S: float, delta_i: float, S_i: float) -> float:
    """Evaluate the Gaussian transition density between two variance points in the redshift-z convention."""
    dS = S - S_i

    if dS <= 0.0:
        raise ValueError("S must be greater than S_i.")

    return (
        1.0 / math.sqrt(2.0 * math.pi * dS)
        * math.exp(-(delta - delta_i) ** 2 / (2.0 * dS))
    )


def _Psi_volterra(
    S: float,
    S_p: float,
    barrier: _BarrierLike,
) -> float:
    """Evaluate the Volterra integral kernel ``Psi(S, S_p)`` in the redshift-z convention."""
    if S == S_p:
        return 0.0

    if S < S_p:
        raise ValueError("S must be greater than S_p.")

    B_S = barrier(S)
    B_Sp = barrier(S_p)

    tP = _P(B_S, S, B_Sp, S_p)

    return (
        0.5 * barrier.derivative(S)
        - 0.5 * (B_S - B_Sp) / (S - S_p)
    ) * tP


def _Psi0_volterra(
    S: float,
    S0: float,
    delta0: float,
    barrier: _BarrierLike,
) -> float:
    """Evaluate the inhomogeneous Volterra term ``Psi(S, S0)`` in the redshift-z convention."""
    B_S = barrier(S)

    tP0 = _P(B_S, S, delta0, S0)

    return (
        0.5 * barrier.derivative(S)
        - 0.5 * (B_S - delta0) / (S - S0)
    ) * tP0


def solve_volterra(
    S: float,
    S0: float,
    delta0: float,
    barrier: _BarrierLike,
    nbS: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the Volterra equation for the conditional first-crossing
    distribution in the redshift-z convention.

    Parameters
    ----------
    S : float
        Final variance at redshift z.
    S0 : float
        Initial (conditioning) variance at redshift z.
    delta0 : float
        Initial overdensity at redshift z.
    barrier : BarrierLike
        Callable barrier implementing ``barrier(S)`` and
        ``barrier.derivative(S)``.
    nbS : int, default=100
        Number of equally spaced variance-grid points, including both endpoints.

    Returns
    -------
    listS : ndarray
        Uniform variance grid at redshift z.
    listfS : ndarray
        Conditional first-crossing distribution f(S | S0, delta0) in the redshift-z convention.
    listF : ndarray
        Cumulative first-crossing distribution integrated from ``S0`` in the redshift-z convention.

    Raises
    ------
    ValueError
        If ``S0 < 0``, ``S <= S0``, or ``nbS < 2``.
    """
    if S0 < 0.0:
        raise ValueError("S0 must be non-negative.")

    if S <= S0:
        raise ValueError("S must be greater than S0.")

    if nbS < 2:
        raise ValueError("nbS must be at least 2.")

    listS = np.linspace(S0, S, nbS)
    listfS = np.zeros(nbS, dtype=float)
    listF = np.zeros(nbS, dtype=float)

    dS = (S - S0) / (nbS - 1)

    # Initialize the first-crossing distribution.
    for i in range(1, nbS):
        Si = listS[i]
        listfS[i] = -2.0 * _Psi0_volterra(Si, S0, delta0, barrier)

    # Solve the Volterra equation recursively.
    for i in range(1, nbS):
        Si = listS[i]

        for j in range(1, i):
            Sj = listS[j]

            # Trapezoidal integration weight.
            wj = 0.5 * (listS[j + 1] - listS[j - 1])

            listfS[i] += (
                2.0
                * wj
                * listfS[j]
                * _Psi_volterra(Si, Sj, barrier)
            )

        # Cumulative integral from S0 to Si.
        listF[i] = listF[i - 1] + 0.5 * dS * (
            listfS[i - 1] + listfS[i]
        )

    return listS, listfS, listF


def solve_volterra_double_barrier(
    S2: float,
    z2: float,
    S1: float,
    z1: float,
    barrier: _BarrierLike,
    cosmology: Cosmology = PLANCK2018,
    nbS: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the Volterra equation for the conditional two-barrier first-crossing
    distribution.

    Parameters
    ----------
    S2 : float
        Final density variance, measured at redshift z2. S2 = S(M2,z2) = S(M2,z=0) D(z2)^2
    z2 : float
        Final redshift.
    S1 : float
        Initial density variance, measured at redshift z1. S1 = S(M1,z1) = S(M1,z=0) D(z1)^2
    z1 : float
        Initial redshift.
    barrier : BarrierLike
        Callable barrier implementing ``barrier(S)`` and
        ``barrier.derivative(S)``.
    cosmology : Cosmology, default=PLANCK2018
        Cosmology instance used to compute the growth factor.
    nbS : int, default=100
        Number of equally spaced variance-grid points, including both endpoints.

    Returns
    -------
    listS : ndarray
        Uniform variance grid.
    listfS : ndarray
        Conditional two-barrier first-crossing distribution f(S2, z2 | S1, z1).
    listF : ndarray
        Cumulative two-barrier first-crossing distribution integrated from ``S0``.

    Raises
    ------
    ValueError
        If z2 < z1, or if the target barrier is not above
        the initial barrier over the relevant variance interval.
    """
    if z2 < z1:
        raise ValueError("z2 must be greater than or equal to z1.")

    Dz2 = cosmology.growth_factor(z2)
    Dz1 = cosmology.growth_factor(z1)
    ratio = Dz2/Dz1
    
    S2_z2 = S2
    S1_z2 = S1 * ratio**2
    
    delta1_z2 = barrier(S1) * ratio
    
    # Check barrier ordering at S1_z2.
    # For the standard ST barrier (gamma > 1/2, beta > 0),
    # this endpoint check guarantees ordering over [0, S1_z2].
    B_target = barrier(S1_z2)
    B_initial = delta1_z2

    if B_target <= B_initial:
        raise ValueError(
            "Invalid barrier ordering: the target barrier is not "
            "above the initial barrier at S1_z2."
        )

    return solve_volterra(S2_z2, S1_z2, delta1_z2, barrier, nbS)


def solve_volterra_0(
    S: float,
    S0: float,
    delta0: float,
    barrier: _BarrierLike,
    z: float = 0.0,
    cosmology: Cosmology = PLANCK2018,
    nbS: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the Volterra equation for the conditional first-crossing
    distribution in the present-day density convention.

    This function is analogous to ``solve_volterra`` but assumes all variances and overdensities are evaluated at redshift z=0.

    Parameters
    ----------
    S : float
        Final present-day variance ``S = S(z=0)``.
    S0 : float
        Initial (conditioning) present-day variance ``S0 = S(z=0)``.
    delta0 : float
        Initial present-day overdensity ``delta0 = delta(z=0)``.
    barrier : BarrierLike
            Callable barrier implementing ``barrier(S)`` and
            ``barrier.derivative(S)``.
    z : float, default=0.0
        Redshift.
    cosmology : Cosmology, default=PLANCK2018
        Cosmology instance used to compute the growth factor.
    nbS : int, default=100
        Number of equally spaced variance-grid points, including both endpoints.

    Returns
    -------
    listS : ndarray
        Uniform present-day variance grid.
    listfS : ndarray
        Conditional first-crossing distribution f(S | S0, delta0) in the present-day density convention.
    listF : ndarray
        Cumulative first-crossing distribution integrated from ``S0`` in the present-day density convention.

    Raises
    ------
    ValueError
        If ``S0 < 0``, ``S <= S0``, or ``nbS < 2``.
    """
    
    growth = cosmology.growth_factor(z)
    S_z = S * growth**2
    S0_z = S0 * growth**2
    delta0_z = delta0 * growth
    
    listS, listfS, listF = solve_volterra(S_z, S0_z, delta0_z, barrier, nbS)
    
    listS_0 = listS / growth**2
    listfS_0 = listfS * growth**2
    listF_0 = listF

    return listS_0, listfS_0, listF_0


def solve_volterra_double_barrier_0(
    S2: float,
    z2: float,
    S1: float,
    z1: float,
    barrier: _BarrierLike,
    cosmology: Cosmology = PLANCK2018,
    nbS: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the Volterra equation for the conditional first-crossing
    distribution with a double barrier in the present-day density convention.

    This function is analogous to ``solve_volterra`` but assumes all variances and overdensities are evaluated at redshift z=0.

    Parameters
    ----------
    S2 : float
        Final present-day variance.
    z2 : float
        Redshift corresponding to the final variance S2.
    S1 : float
        Initial present-day variance.
    z1 : float
        Redshift corresponding to the initial variance S1.
    barrier : BarrierLike
        Callable barrier implementing ``barrier(S)`` and ``barrier.derivative(S)``.
    cosmology : Cosmology, default=PLANCK2018
        Cosmology instance used to compute the growth factor.
    nbS : int, default=100
        Number of equally spaced variance-grid points, including both endpoints.

    Returns
    -------
    listS : ndarray
        Uniform variance grid.
    listfS : ndarray
        Conditional first-crossing distribution f(S2 | S1) with the double barrier in the present-day density convention.
    listF : ndarray
        Cumulative first-crossing distribution integrated from ``S1`` in the present-day density convention.
    """
    growth2 = cosmology.growth_factor(z2)
    growth1 = cosmology.growth_factor(z1)
    S2_z2 = S2 * growth2**2
    S1_z1 = S1 * growth1**2

    listS, listfS, listF = solve_volterra_double_barrier(S2_z2, z2, S1_z1, z1, barrier, cosmology, nbS)
    listS_0 = listS / growth2**2
    listfS_0 = listfS * growth2**2
    listF_0 = listF

    return listS_0, listfS_0, listF_0


__all__ = ["solve_volterra", "solve_volterra_double_barrier", "solve_volterra_double_barrier_0", "solve_volterra_0"]