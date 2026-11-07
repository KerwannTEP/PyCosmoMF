from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PressSchechterBarrier:
    """
    Constant Press-Schechter (Press & Schechter 1974) excursion-set barrier:

        B(S) = delta_c
    
    Parameters
    ----------
    delta_c : float
        Critical overdensity.
    """
    delta_c: float = DELTA_C

    def __call__(self, S=None):
        return self.delta_c
    
    barrier = __call__

    def derivative(self, S=None):
        return 0.0

    def second_derivative(self, S=None):
        return 0.0