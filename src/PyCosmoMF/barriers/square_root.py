import numpy as np

from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class SquareRootBarrier:
    """
    Square-root excursion-set barrier (Giocoli et al. 2007):

        B(S) = sqrt(q)*delta_c + beta * sqrt(S)
    """
    q: float = 0.55
    beta: float = 0.5
    delta_c: float = DELTA_C

    def __call__(self, S):
        return np.sqrt(self.q)*self.delta_c + self.beta * S**0.5
    
    barrier = __call__

    def derivative(self, S):
        return 0.5 * self.beta * S**(-0.5)

    def second_derivative(self, S):
        return -0.25 * self.beta * S**(-1.5)
