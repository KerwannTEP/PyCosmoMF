
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from ..barriers.linear import LinearBarrier


@dataclass(frozen=True)
class LinearFunction:
    """
    Exact first-crossing distributions for a linear excursion-set barrier.

    Parameters
    ----------
    barrier : LinearBarrier, default=LinearBarrier()
        Barrier used to calculate the crossing distributions.
    """

    barrier: LinearBarrier = LinearBarrier()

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
            When ``S > S0``, if ``delta0`` is not below the barrier at ``S0``.
        """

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
            When ``S > S0``, if ``delta0`` is not below the barrier at ``S0``.
        """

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

        alpha = self.barrier(0.0)
        gamma = self.barrier.derivative(0.0)

        return (
            alpha / np.sqrt(2.0 * np.pi * S**3)
            * np.exp(-(alpha + gamma * S)**2 / (2.0 * S))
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

        alpha = self.barrier(0.0)
        gamma = self.barrier.derivative(0.0)

        term1 = erfc((alpha + gamma * S) / np.sqrt(2.0 * S))
        term2 = np.exp(-2.0 * gamma * alpha) * erfc(
            (alpha - gamma * S) / np.sqrt(2.0 * S)
        )

        return 0.5 * (term1 + term2)
