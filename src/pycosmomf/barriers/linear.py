from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class LinearBarrier:
    """
    Linear excursion-set barrier, ``B(S) = alpha + gamma * S``.

    Parameters
    ----------
    alpha : float, default=DELTA_C
        Barrier value at ``S = 0``.
    gamma : float, default=1.0
        Slope of the barrier with respect to ``S``.
    """

    alpha: float = DELTA_C
    gamma: float = 1.0

    def __call__(self, S):
        """Evaluate the barrier at variance ``S``."""
        return self.alpha + self.gamma * S
    
    barrier = __call__

    def derivative(self, S=None):
        """Return the first derivative of the barrier with respect to ``S``."""
        return self.gamma

    def second_derivative(self, S=None):
        """Return the second derivative of the barrier with respect to ``S``."""
        return 0.0