import numpy as np

from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class SquareRootBarrier:
    """
    Square-root excursion-set barrier (Giocoli et al. 2007),
    ``B(S) = sqrt(q) * delta_c + beta * sqrt(S)``.

    Parameters
    ----------
    q : float, default=0.55
        Parameter controlling the constant barrier contribution.
    beta : float, default=0.5
        Amplitude of the square-root term.
    delta_c : float, default=DELTA_C
        Critical overdensity.
    """

    q: float = 0.55
    beta: float = 0.5
    delta_c: float = DELTA_C

    def __call__(self, S):
        """Evaluate the barrier at variance ``S``."""
        return np.sqrt(self.q)*self.delta_c + self.beta * S**0.5
    
    barrier = __call__

    def derivative(self, S):
        """Return the first derivative of the barrier with respect to ``S``."""
        return 0.5 * self.beta * S**(-0.5)

    def second_derivative(self, S):
        """Return the second derivative of the barrier with respect to ``S``."""
        return -0.25 * self.beta * S**(-1.5)
