"""Warren et al. unconditional first-crossing fit."""

from dataclasses import dataclass

import numpy as np
from scipy.special import exp1, gamma, gammaincc

from ..constants.cosmology import PLANCK2018, Cosmology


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
        Evaluate the unconditional first-crossing distribution in the redshift-z convention.

        Parameters
        ----------
        S : float
            Density variance in the redshift-z convention.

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
        Evaluate the unconditional collapsed fraction in the redshift-z convention.

        Parameters
        ----------
        S : float
            Density variance in the redshift-z convention.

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

    def f_unconditional_0(
        self,
        S: float,
        z: float = 0.0,
        cosmology: Cosmology = PLANCK2018,
    ) -> float:
        """
        Evaluate the unconditional first-crossing distribution in the present-day convention.

        The variance is rescaled to the redshift-z convention:
        ``f0(S) = f(S*D(z)**2) * D(z)**2``.

        Parameters
        ----------
        S : float
            Present-day density variance ``S = S(z=0)``.
        z : float, default=0.0
            Redshift.
        cosmology : Cosmology, default=PLANCK2018
            Cosmology used to evaluate the linear growth factor.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """
        growth = cosmology.growth_factor(z)
        S_z = S * growth**2
        
        return self.f_unconditional(S_z) * growth**2
        
    def fcoll_unconditional_0(
        self,
        S: float,
        z: float = 0.0,
        cosmology: Cosmology = PLANCK2018,
    ) -> float:
        """
        Evaluate the unconditional collapsed mass fraction by integration in the present-day density convention.

        Parameters
        ----------
        S : float
            Final present-day variance ``S = S(z=0)``.
        z : float, default=0.0
            Redshift.
        cosmology : Cosmology, default=PLANCK2018
            Cosmology used to evaluate the linear growth factor.

        Returns
        -------
        float
            Unconditional collapsed mass fraction in the present-day density convention, or zero when ``S <= 0``.

        """

        growth = cosmology.growth_factor(z)
        S_z = S * growth**2
        
        return self.fcoll_unconditional(S_z)