from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class _BarrierLike(Protocol):
    """Barrier interface required by the Volterra solver."""

    def __call__(self, S: float) -> float:
        ...

    def derivative(self, S: float) -> float:
        ...


def _P(delta: float, S: float, delta_i: float, S_i: float) -> float:
    """Evaluate the Gaussian transition density between two variance points."""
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
    """Evaluate the Volterra integral kernel ``Psi(S, S_p)``."""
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
    """Evaluate the inhomogeneous Volterra term ``Psi(S, S0)``."""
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
    distribution.

    Parameters
    ----------
    S : float
        Final variance.
    S0 : float
        Initial (conditioning) variance.
    delta0 : float
        Initial overdensity.
    barrier : BarrierLike
        Callable barrier implementing ``barrier(S)`` and
        ``barrier.derivative(S)``.
    nbS : int, default=100
        Number of equally spaced variance-grid points, including both endpoints.

    Returns
    -------
    listS : ndarray
        Uniform variance grid.
    listfS : ndarray
        Conditional first-crossing distribution f(S | S0, delta0).
    listF : ndarray
        Cumulative first-crossing distribution integrated from ``S0``.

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


__all__ = ["solve_volterra"]