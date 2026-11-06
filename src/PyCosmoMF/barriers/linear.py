from dataclasses import dataclass


@dataclass(frozen=True)
class LinearBarrier:
    """
    Linear excursion-set barrier.

        B(S) = alpha + beta * S

    Parameters
    ----------
    alpha : float
        Barrier value at S = 0.
    gamma : float
        Barrier slope.
    S : float
        Square of the density fluctuation, σ^2.
    """

    alpha: float
    beta: float
    S: float

    def __call__(self, S):
        """Evaluate the barrier at variance S."""
        return self.alpha + self.beta * S

    def derivative(self, S=None):
        """First derivative of the barrier."""
        return self.beta

    def second_derivative(self, S=None):
        """Second derivative of the barrier."""
        return 0.0