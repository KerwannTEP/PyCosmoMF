
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class BarkanaFunction:
    """
    Barkana & Loeb (2004) conditional first-crossing prescription.

    The conditional distribution is constructed from the Sheth-Tormen (2001)
    unconditional distribution and the Press-Schechter conditional-to-
    unconditional ratio.

    Parameters
    ----------
    delta_c : float, default=DELTA_C
        Critical overdensity.
    A : float, default=0.322
        Sheth-Tormen (2001) normalization parameter.
    a : float, default=0.75
        Sheth-Tormen (2001) parameter.
    q : float, default=0.3
        Sheth-Tormen (2001) exponent parameter.
    """

    delta_c: float = DELTA_C

    # Sheth-Tormen (2001) parameters
    A: float = 0.322
    a: float = 0.75
    q: float = 0.3

    def log_f_st01(self, S: float) -> float:
        """
        Return the logarithm of the unconditional Sheth-Tormen (2001) distribution.

        Parameters
        ----------
        S : float
            Density variance.

        Returns
        -------
        float
            Logarithm of the unconditional first-crossing distribution.
        """

        nu = self.delta_c / np.sqrt(S)

        return (
            np.log(self.A)
            + np.log(nu / S)
            + 0.5 * np.log(self.a / (2.0 * np.pi))
            + np.log1p((self.a * nu**2)**(-self.q))
            - self.a * nu**2 / 2.0
        )

    def __call__(self, S: float, S0: float, delta0: float) -> float:
        """
        Evaluate the conditional first-crossing distribution.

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

        Raises
        ------
        ValueError
            When ``S > S0``, if ``S0 < 0`` or ``S <= 0``.

        Notes
        -----
        For ``delta0 >= delta_c``, the conditional formula is evaluated as
        its signed algebraic continuation.
        """

        if S <= S0:
            return 0.0

        if S0 < 0:
            raise ValueError("Requires S0 >= 0.")

        if S <= 0:
            raise ValueError("Requires S > 0.")

        # if delta0 >= self.delta_c:
        #     raise ValueError("Requires delta0 < delta_c.")

        dS = S - S0
        ddelta = self.delta_c - delta0
        if ddelta == 0:
            return 0.0

        log_ratio = (
            np.log(abs(ddelta / self.delta_c))
            + 1.5 * (np.log(S) - np.log(dS))
            - ddelta**2 / (2.0 * dS)
            + self.delta_c**2 / (2.0 * S)
        )

        return float(np.sign(ddelta) * np.exp(self.log_f_st01(S) + log_ratio))
    
    f = __call__

    def fcoll(
        self,
        S: float,
        S0: float,
        delta0: float,
        epsabs: float = 1e-5,
        epsrel: float = 1e-5,
    ) -> float:
        """
        Evaluate the conditional collapsed mass fraction by integration.

        Parameters
        ----------
        S : float
            Final density variance.
        S0 : float
            Initial density variance.
        delta0 : float
            Initial overdensity.
        epsabs : float, default=1e-5
            Absolute tolerance for numerical integration.
        epsrel : float, default=1e-5
            Relative tolerance for numerical integration.

        Returns
        -------
        float
            Conditional collapsed mass fraction, or zero when ``S <= S0``.

        Raises
        ------
        ValueError
            When ``S > S0``, if ``S0 < 0`` or ``delta0 >= delta_c``.
        """

        if S <= S0:
            return 0.0

        if S0 < 0:
            raise ValueError("Requires S0 >= 0.")

        if delta0 >= self.delta_c:
            raise ValueError("Requires delta0 < delta_c.")

        result, error = quad(
            lambda Sp: self(Sp, S0, delta0),
            S0,
            S,
            epsabs=epsabs,
            epsrel=epsrel,
        )

        return result
