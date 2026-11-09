
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PressSchechterFunction:
    """
    Exact first-crossing distributions for the constant Press-Schechter barrier.

    The barrier is ``B(S) = delta_c``.

    Parameters
    ----------
    delta_c : float, default=DELTA_C
        Critical overdensity.
    """

    delta_c: float = DELTA_C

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
            When ``S > S0``, if ``delta0`` is not below ``delta_c``.
        """

        if S <= S0:
            return 0.0

        ddelta = self.delta_c - delta0

        if ddelta <= 0:
            raise ValueError("Requires delta0 < delta_c.")

        dS = S - S0

        return (
            ddelta / np.sqrt(2.0 * np.pi * dS**3)
            * np.exp(-ddelta**2 / (2.0 * dS))
        )
        
    f = __call__

    def fcoll(self, S: float, S0: float, delta0: float) -> float:
        """
        Evaluate the conditional collapsed fraction.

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
            Conditional collapsed fraction, or zero when ``S <= S0``.

        Raises
        ------
        ValueError
            When ``S > S0``, if ``delta0`` is not below ``delta_c``.
        """

        if S <= S0:
            return 0.0

        ddelta = self.delta_c - delta0

        if ddelta <= 0:
            raise ValueError("Requires delta0 < delta_c.")

        dS = S - S0

        return erfc(ddelta / np.sqrt(2.0 * dS))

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

        if S <= 0:
            return 0.0

        return (
            self.delta_c / np.sqrt(2.0 * np.pi * S**3)
            * np.exp(-self.delta_c**2 / (2.0 * S))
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
            Unconditional collapsed fraction, or zero when ``S <= 0``.
        """

        if S <= 0:
            return 0.0

        return erfc(self.delta_c / np.sqrt(2.0 * S))
