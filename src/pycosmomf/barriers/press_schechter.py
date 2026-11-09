from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PressSchechterBarrier:
    """
    Constant Press-Schechter (Press & Schechter 1974) barrier,
    ``B(S) = delta_c``.

    Parameters
    ----------
    delta_c : float, default=DELTA_C
        Critical overdensity that sets the barrier height.
    """

    delta_c: float = DELTA_C

    def __call__(self, S=None):
        """Evaluate the constant barrier at variance ``S``."""
        return self.delta_c
    
    barrier = __call__

    def derivative(self, S=None):
        """Return the first derivative of the barrier with respect to ``S``."""
        return 0.0

    def second_derivative(self, S=None):
        """Return the second derivative of the barrier with respect to ``S``."""
        return 0.0