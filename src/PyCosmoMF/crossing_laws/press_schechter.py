
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PressSchechterFunction:
    """
    Exact Press-Schechter first-crossing distribution
    for a constant barrier B(S) = delta_c.
    """

    delta_c: float = DELTA_C

    def __call__(self, S: float, S0: float, delta0: float) -> float:
        """Conditional first-crossing distribution."""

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
        """Conditional collapsed fraction."""

        if S <= S0:
            return 0.0

        ddelta = self.delta_c - delta0

        if ddelta <= 0:
            raise ValueError("Requires delta0 < delta_c.")

        dS = S - S0

        return erfc(ddelta / np.sqrt(2.0 * dS))

    def f_unconditional(self, S: float) -> float:
        """Unconditional first-crossing distribution."""

        if S <= 0:
            return 0.0

        return (
            self.delta_c / np.sqrt(2.0 * np.pi * S**3)
            * np.exp(-self.delta_c**2 / (2.0 * S))
        )

    def fcoll_unconditional(self, S: float) -> float:
        """Unconditional collapsed fraction."""

        if S <= 0:
            return 0.0

        return erfc(self.delta_c / np.sqrt(2.0 * S))
