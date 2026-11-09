
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.special import erfc, gamma, gammaincc

from ..barriers.sheth_tormen import ShethTormenBarrier
from ..constants.numerical import DELTA_C

@dataclass(frozen=True)
class ShethTormenFunction:
    """
    Sheth-Tormen (ST02) first-crossing approximation.

    Conditional first-crossing distribution:
        ST02 expression with a Taylor expansion of the barrier.

    Unconditional first-crossing distribution:
        Conditional expression evaluated at S0 = 0, delta0 = 0.

    Conditional collapsed fraction:
        Secant approximation + first-order quadratic-curvature correction.

    Unconditional collapsed fraction:
        Conditional expression evaluated at S0 = 0, delta0 = 0.
    """

    barrier: ShethTormenBarrier = ShethTormenBarrier()
    nmax: int = 5
    p: float = 0.3

    def __post_init__(self):
        if self.nmax < 0:
            raise ValueError("nmax must be non-negative.")
        
        if not 0.0 <= self.p < 0.5:
            raise ValueError("p must satisfy 0 <= p < 1/2.")


    def __call__(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """Conditional ST02 first-crossing distribution."""

        if S <= S0:
            return 0.0

        dS = S - S0
        B = self.barrier(S)

        # Taylor expansion of the barrier around S
        T = B - delta0

        for n in range(1, self.nmax + 1):
            T += (
                (S0 - S)**n
                / factorial(n)
                * self.barrier.derivative_n(n, S)
            )

        return (
            abs(T)
            / np.sqrt(2.0 * np.pi * dS**3)
            * np.exp(-(B - delta0)**2 / (2.0 * dS))
        )
        
    f = __call__

    def f_unconditional(self, S: float) -> float:
        """Unconditional ST02 first-crossing distribution."""

        if S <= 0.0:
            return 0.0
        
        a = self.barrier.a
        
        return (self.A_st01
                * np.sqrt(a / (2.0 * np.pi))
                * (1.0 + (S / (a * DELTA_C**2))**self.p)
                * DELTA_C / S**1.5
                * np.exp(-a * DELTA_C**2 / (2.0 * S)))
            


    def _fcoll_secant(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """Conditional collapsed fraction using a secant barrier."""

        dS = S - S0

        if dS <= 0.0:
            return 0.0

        A = self.barrier(S0) - delta0

        if A <= 0.0:
            return 1.0

        b = (self.barrier(S) - self.barrier(S0)) / dS

        term1 = np.exp(-2.0 * A * b) * erfc(
            (A - b * dS) / np.sqrt(2.0 * dS)
        )

        term2 = erfc(
            (A + b * dS) / np.sqrt(2.0 * dS)
        )

        return 0.5 * (term1 + term2)

    def _delta_fcoll_curvature(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """First-order correction due to barrier curvature."""

        L = S - S0

        if L <= 0.0:
            return 0.0

        # Initial distance to the barrier and secant slope
        A = self.barrier(S0) - delta0
        b = (self.barrier(S) - self.barrier(S0)) / L

        if A <= 0.0:
            return 0.0

        # Midpoint-matched quadratic curvature
        Bmid = self.barrier(S0 + L / 2.0)

        q = 4.0 / L**2 * (
            Bmid
            - 0.5 * (self.barrier(S0) + self.barrier(S))
        )

        # Parameters of the analytical integrals
        u = A / np.sqrt(2.0 * L)
        v = b * np.sqrt(L / 2.0)
        k = A * b

        # Exponential factors
        term1 = np.exp(-2.0 * k) * erfc(u - v)
        term2 = erfc(u + v)

        # Scaled integrals
        Jm_scaled = (
            np.sqrt(np.pi) / (np.sqrt(2.0) * A)
            * (term1 + term2)
        )

        Jp_scaled = (
            np.sqrt(np.pi) / (np.sqrt(2.0) * b)
            * (term1 - term2)
        )

        J3_scaled = (
            Jp_scaled
            + A**2 * Jm_scaled
            - 2.0 * np.sqrt(L)
            * np.exp(-k - u**2 - v**2)
        ) / b**2

        # First-order curvature correction
        deltaF = -A * q / np.sqrt(2.0 * np.pi) * (
            A * L * Jm_scaled
            + (b * L - A) * Jp_scaled
            - b * J3_scaled
        )

        return deltaF

    def fcoll(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """Conditional collapsed fraction: secant + curvature."""

        L = S - S0

        if L <= 0.0:
            return 0.0

        A = self.barrier(S0) - delta0

        if A <= 0.0:
            return 1.0

        Fsec = self._fcoll_secant(S, S0, delta0)

        deltaF = self._delta_fcoll_curvature(
            S, S0, delta0
        )

        return float(np.clip(Fsec + deltaF, 0.0, 1.0))

    def fcoll_unconditional(self, S: float) -> float:
        """Unconditional collapsed fraction."""

        if S <= 0.0:
            return 0.0
 
        a = self.barrier.a
 
        Anorm = 1.0 / (1.0 + 2.0**(-self.p) * gamma(0.5 - self.p) / np.sqrt(np.pi))
        u = a * DELTA_C**2 / (2.0 * S)
 
        # Gamma(1/2 - p, u): upper incomplete gamma, unregularized
        Gnum = gammaincc(0.5 - self.p, u) * gamma(0.5 - self.p)
 
        return Anorm * (erfc(np.sqrt(u)) + 2.0**(-self.p) * Gnum / np.sqrt(np.pi))

