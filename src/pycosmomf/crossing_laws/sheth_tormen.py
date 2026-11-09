
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.special import erfc, gamma, gammaincc

from ..barriers.sheth_tormen import ShethTormenBarrier

@dataclass(frozen=True)
class ShethTormenFunction:
    """
    Sheth-Tormen (ST02) first-crossing and collapsed-fraction approximations.

    The conditional first-crossing distribution uses a Taylor expansion of
    the barrier. The conditional collapsed fraction combines a secant
    approximation with a first-order curvature correction.

    Parameters
    ----------
    barrier : ShethTormenBarrier, default=ShethTormenBarrier()
        Barrier used to calculate the crossing distributions.
    nmax : int, default=5
        Highest derivative order used in the Taylor approximation.
    p : float, default=0.3
        Exponent parameter for the unconditional distribution.
    """

    barrier: ShethTormenBarrier = ShethTormenBarrier()
    nmax: int = 5
    p: float = 0.3

    def __post_init__(self):
        """
        Validate the Taylor order and exponent parameter.

        Raises
        ------
        ValueError
            If ``nmax < 0`` or ``p`` is outside ``[0, 0.5)``.
        """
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
        """
        Evaluate the conditional ST02 first-crossing distribution.

        Parameters
        ----------
        S : float
            Final density variance.
        S0 : float
            Initial density variance.
        delta0 : float
            Initial overdensity.

        Returns
        -------
        float
            Conditional first-crossing distribution, or zero when ``S <= S0``.
        """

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
        """
        Evaluate the unconditional ST02 first-crossing distribution.

        Parameters
        ----------
        S : float
            Density variance.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """

        if S <= 0.0:
            return 0.0
        
        Anorm = 1.0 / (1.0 + 2.0**(-self.p) * gamma(0.5 - self.p) / np.sqrt(np.pi))
        a = self.barrier.a
        delta_c = self.barrier.delta_c
        
        return (Anorm
                * np.sqrt(a / (2.0 * np.pi))
                * (1.0 + (S / (a * delta_c**2))**self.p)
                * delta_c / S**1.5
                * np.exp(-a * delta_c**2 / (2.0 * S)))
            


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
        """
        Evaluate the conditional collapsed fraction.

        Combines the secant-barrier approximation with a first-order
        curvature correction.

        Parameters
        ----------
        S : float
            Final density variance.
        S0 : float
            Initial density variance.
        delta0 : float
            Initial overdensity.

        Returns
        -------
        float
            Conditional collapsed fraction, clipped to the interval [0, 1].
        """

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
        """
        Evaluate the unconditional collapsed fraction.

        Parameters
        ----------
        S : float
            Density variance.

        Returns
        -------
        float
            Unconditional collapsed fraction, or zero when ``S <= 0``.
        """

        if S <= 0.0:
            return 0.0
 
        a = self.barrier.a
 
        Anorm = 1.0 / (1.0 + 2.0**(-self.p) * gamma(0.5 - self.p) / np.sqrt(np.pi))
        u = a * self.barrier.delta_c**2 / (2.0 * S)
 
        # Gamma(1/2 - p, u): upper incomplete gamma, unregularized
        Gnum = gammaincc(0.5 - self.p, u) * gamma(0.5 - self.p)
 
        return Anorm * (erfc(np.sqrt(u)) + 2.0**(-self.p) * Gnum / np.sqrt(np.pi))
