"""Jenkins et al. unconditional first-crossing fit."""

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma, gammainc

from ..constants.cosmology import PLANCK2018, Cosmology


@dataclass(frozen=True)
class JenkinsFunction:
    """
    Jenkins et al. (2001) unconditional first-crossing distribution and
    collapsed-fraction fit.

    This fit is unnormalized by default.

    Parameters
    ----------
    A : float, default=0.315
        Overall amplitude.
    b : float, default=0.61
        Offset in the logarithmic variance variable.
    c : float, default=3.8
        Exponent of the absolute logarithmic variable.
    """

    A: float = 0.315
    b: float = 0.61
    c: float = 3.8

    def __post_init__(self) -> None:
        """
        Validate the fit parameters.

        Raises
        ------
        ValueError
            If ``A`` is negative or ``c`` is non-positive.
        """
        if self.A < 0.0 or self.c <= 0.0:
            raise ValueError("A must be non-negative and c must be positive.")

    def _w(self, S: float) -> float:
        """Return the shifted logarithmic inverse-variance variable."""
        return self.b - 0.5 * np.log(S)

    def f_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional first-crossing distribution.

        Parameters
        ----------
        S : float
            Density variance at redshift z.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """
        if S <= 0.0:
            return 0.0

        w = self._w(S)
        return float(
            self.A / (2.0 * S) * np.exp(-abs(w) ** self.c)
        )

    def fcoll_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional collapsed fraction.

        Parameters
        ----------
        S : float
            Density variance at redshift z.

        Returns
        -------
        float
            Unconditional collapsed fraction integrated from zero to ``S``,
            or zero when ``S <= 0``.
        """
        if S <= 0.0:
            return 0.0

        shape = 1.0 / self.c
        w = self._w(S)
        return float(
            self.A
            * gamma(shape)
            / self.c
            * (1.0 - np.sign(w) * gammainc(shape, abs(w) ** self.c))
        )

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