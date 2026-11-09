
import math

from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class ShethTormenBarrier:
    """
    Sheth-Tormen ellipsoidal-collapse barrier (Sheth & Tormen 2001).

    The barrier is ``B(S) = sqrt(a) * delta_c * (1 + beta * x**gamma)``,
    where ``x = S / (a * delta_c**2)``.

    Parameters
    ----------
    a : float, default=0.707
        Ellipsoidal-collapse parameter.
    beta : float, default=0.485
        Barrier amplitude parameter.
    gamma : float, default=0.615
        Barrier exponent parameter.
    delta_c : float, default=DELTA_C
        Critical overdensity.
    """

    a: float = 0.707
    beta: float = 0.485
    gamma: float = 0.615
    delta_c: float = DELTA_C

    def __call__(self, S: float) -> float:
        """Evaluate the barrier at variance ``S``."""

        x = S / (self.a * self.delta_c**2)

        return (
            math.sqrt(self.a)
            * self.delta_c
            * (1.0 + self.beta * x**self.gamma)
        )
        
    barrier = __call__

    def derivative_n(self, n: int, S: float) -> float:
        """
        Return the ``n``-th derivative of the barrier with respect to ``S``.

        For ``n = 0``, return ``B(S)``. For ``n >= 1``, the derivative is

        ``sqrt(a) * delta_c * beta * prod(gamma-k) /``
        ``(a * delta_c**2)**n * x**(gamma-n)``,
        where the product is over ``k = 0, ..., n-1`` and
        ``x = S / (a * delta_c**2)``.

        Parameters
        ----------
        n : int
            Non-negative derivative order.
        S : float
            Density variance at which to evaluate the derivative.

        Raises
        ------
        ValueError
            If ``n`` is negative.
        """

        if n < 0:
            raise ValueError("n must be non-negative.")

        if n == 0:
            return self(S)

        x = S / (self.a * self.delta_c**2)

        coefficient = math.prod(
            self.gamma - k for k in range(n)
        )

        return (
            math.sqrt(self.a)
            * self.delta_c
            * self.beta
            * coefficient
            / (self.a * self.delta_c**2)**n
            * x**(self.gamma - n)
        )

    def derivative(self, S: float) -> float:
        """Return the first derivative of the barrier at variance ``S``."""

        return self.derivative_n(1, S)

    def second_derivative(self, S: float) -> float:
        """Return the second derivative of the barrier at variance ``S``."""

        return self.derivative_n(2, S)

    def T(
        self,
        S: float,
        S_0: float,
        delta_0: float,
        nmax: int = 5,
    ) -> float:
        """
        Evaluate the Taylor approximation of the barrier at ``S``.

        ``T(S|S_0, delta_0) = sum((S_0-S)**n / n! * B^(n)(S)) - delta_0``,
        with the sum from ``n = 0`` to ``nmax``.

        Parameters
        ----------
        S : float
            Density variance at which to evaluate the approximation.
        S_0 : float
            Initial density variance.
        delta_0 : float
            Initial overdensity.
        nmax : int, default=5
            Highest derivative order in the Taylor expansion.

        Raises
        ------
        ValueError
            If ``nmax`` is negative.
        """

        if nmax < 0:
            raise ValueError("nmax must be non-negative.")

        dS = S_0 - S

        result = self(S) - delta_0

        for n in range(1, nmax + 1):
            result += (
                dS**n
                / math.factorial(n)
                * self.derivative_n(n, S)
            )

        return result
