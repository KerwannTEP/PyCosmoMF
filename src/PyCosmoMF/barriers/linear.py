from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class LinearBarrier:
    """
    Linear excursion-set barrier.

        B(S) = alpha + gamma * S

    Parameters
    ----------
    alpha : float
        Barrier value at S = 0.
    gamma : float
        Barrier slope.
    """

    alpha: float = DELTA_C
    gamma: float = 1.0

    def __call__(self, S):
        """Evaluate the barrier at variance S."""
        return self.alpha + self.gamma * S
    
    barrier = __call__

    def derivative(self, S=None):
        """First derivative of the barrier."""
        return self.gamma

    def second_derivative(self, S=None):
        """Second derivative of the barrier."""
        return 0.0