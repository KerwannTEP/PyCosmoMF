"""Warren et al. unconditional first-crossing fit."""

from dataclasses import dataclass

import numpy as np
from scipy.special import exp1, gamma, gammaincc


@dataclass(frozen=True)
class WarrenFunction:
    """
    Warren et al. (2006) unconditional first-crossing distribution and
    collapsed-fraction fit.

    The collapsed fraction is not normalized and diverges logarithmically as
    ``S`` tends to infinity when ``E`` is nonzero.

    Parameters
    ----------
    A : float, default=0.193
        Overall amplitude.
    B : float, default=2.184
        Amplitude of the power-law term.
    C : float, default=1.550
        Power-law exponent.
    D : float, default=1.186
        Exponential cutoff parameter.
    E : float, default=1.0
        Constant term in the multiplicity fit.
    """

    A: float = 0.193
    B: float = 2.184
    C: float = 1.550
    D: float = 1.186
    E: float = 1.0

    def __post_init__(self) -> None:
        """
        Validate the fit parameters.

        Raises
        ------
        ValueError
            If ``A`` or ``E`` is negative, or if ``B``, ``C``, or ``D`` is
            non-positive.
        """
        if self.A < 0.0 or self.B <= 0.0 or self.C <= 0.0 or self.D <= 0.0:
            raise ValueError("A must be non-negative; B, C, and D must be positive.")
        if self.E < 0.0:
            raise ValueError("E must be non-negative.")

    def f_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional first-crossing distribution.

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

        sigma = np.sqrt(S)
        return float(
            self.A
            / (2.0 * S)
            * ((self.B / sigma) ** self.C + self.E)
            * np.exp(-self.D / S)
        )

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
            Unconditional collapsed fraction integrated from zero to ``S``,
            or zero when ``S <= 0``.
        """
        if S <= 0.0:
            return 0.0

        x = self.D / S
        power_term = (
            (self.B**2 / self.D) ** (self.C / 2.0)
            * gamma(self.C / 2.0)
            * gammaincc(self.C / 2.0, x)
        )
        constant_term = self.E * exp1(x)
        return float(self.A / 2.0 * (power_term + constant_term))
