
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from ..barriers.linear import LinearBarrier


@dataclass(frozen=True)
class LinearFunction:
    """
    Exact first-crossing distribution for a linear barrier.
    """

    barrier: LinearBarrier = LinearBarrier()

    def __call__(self, S: float, S0: float, delta0: float) -> float:
        """Conditional first-crossing distribution."""

        if S <= S0:
            return 0.0

        ddelta = self.barrier(S0) - delta0

        if ddelta <= 0:
            raise ValueError("Requires delta0 < B(S0).")

        gamma = self.barrier.derivative(S0)
        dS = S - S0

        return (
            ddelta / np.sqrt(2.0 * np.pi * dS**3)
            * np.exp(-(ddelta + gamma * dS)**2 / (2.0 * dS))
        )
        
    f = __call__

    def fcoll(
        self, S: float, S0: float, delta0: float
    ) -> float:
        """Conditional collapsed fraction."""

        if S <= S0:
            return 0.0

        ddelta = self.barrier(S0) - delta0

        if ddelta <= 0:
            raise ValueError("Requires delta0 < B(S0).")

        gamma = self.barrier.derivative(S0)
        dS = S - S0

        term1 = erfc((ddelta + gamma * dS) / np.sqrt(2.0 * dS))
        term2 = np.exp(-2.0 * gamma * ddelta) * erfc(
            (ddelta - gamma * dS) / np.sqrt(2.0 * dS)
        )

        return 0.5 * (term1 + term2)

    def f_unconditional(self, S: float) -> float:
        """Unconditional first-crossing distribution."""

        if S <= 0:
            return 0.0

        alpha = self.barrier(0.0)
        gamma = self.barrier.derivative(0.0)

        return (
            alpha / np.sqrt(2.0 * np.pi * S**3)
            * np.exp(-(alpha + gamma * S)**2 / (2.0 * S))
        )

    def fcoll_unconditional(self, S: float) -> float:
        """Unconditional collapsed fraction."""

        if S <= 0:
            return 0.0

        alpha = self.barrier(0.0)
        gamma = self.barrier.derivative(0.0)

        term1 = erfc((alpha + gamma * S) / np.sqrt(2.0 * S))
        term2 = np.exp(-2.0 * gamma * alpha) * erfc(
            (alpha - gamma * S) / np.sqrt(2.0 * S)
        )

        return 0.5 * (term1 + term2)
