
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class BarkanaFunction:
    """
    Barkana conditional first-crossing prescription (Barkana & Loeb 2004).

    Uses the Sheth-Tormen (2001) unconditional first-crossing
    distribution multiplied by the Press-Schechter conditional
    to unconditional first-crossing ratio.
    """

    delta_c: float = DELTA_C

    # Sheth-Tormen (2001) parameters
    A: float = 0.322
    a: float = 0.75
    q: float = 0.3

    def log_f_st01(self, S: float) -> float:
        """Logarithm of the unconditional ST01 distribution."""

        nu = self.delta_c / np.sqrt(S)

        return (
            np.log(self.A)
            + np.log(nu / S)
            + 0.5 * np.log(self.a / (2.0 * np.pi))
            + np.log1p((self.a * nu**2)**(-self.q))
            - self.a * nu**2 / 2.0
        )

    def __call__(self, S: float, S0: float, delta0: float) -> float:
        """Barkana conditional first-crossing distribution."""

        if S <= S0:
            return 0.0

        if S0 < 0:
            raise ValueError("Requires S0 >= 0.")

        if S <= 0:
            raise ValueError("Requires S > 0.")

        if delta0 >= self.delta_c:
            raise ValueError("Requires delta0 < delta_c.")

        dS = S - S0
        ddelta = self.delta_c - delta0

        log_ratio = (
            np.log(ddelta / self.delta_c)
            + 1.5 * (np.log(S) - np.log(dS))
            - ddelta**2 / (2.0 * dS)
            + self.delta_c**2 / (2.0 * S)
        )

        return np.exp(self.log_f_st01(S) + log_ratio)
    
    f = __call__

    def fcoll(
        self,
        S: float,
        S0: float,
        delta0: float,
        epsabs: float = 1e-5,
        epsrel: float = 1e-5,
    ) -> float:
        """Conditional collapsed mass fraction."""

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
