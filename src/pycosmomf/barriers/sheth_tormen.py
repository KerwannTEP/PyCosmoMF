
import math

from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class ShethTormenBarrier:
    """
    Sheth-Tormen ellipsoidal-collapse barrier (Sheth & Tormen 2001):

        B(S) = sqrt(a) * delta_c *
               (1 + beta * (S / (a * delta_c**2))**gamma)
    """

    a: float = 0.707
    beta: float = 0.485
    gamma: float = 0.615
    delta_c: float = DELTA_C

    def __call__(self, S: float) -> float:
        """Evaluate the barrier B(S)."""

        x = S / (self.a * self.delta_c**2)

        return (
            math.sqrt(self.a)
            * self.delta_c
            * (1.0 + self.beta * x**self.gamma)
        )
        
    barrier = __call__

    def derivative_n(self, n: int, S: float) -> float:
        """
        Compute the n-th derivative of the barrier.

        For n = 0, returns B(S).

        For n >= 1:

            B^(n)(S) = sqrt(a) * delta_c * beta
                       * prod_{k=0}^{n-1}(gamma-k)
                       / (a * delta_c**2)**n
                       * x**(gamma-n)

        where x = S / (a * delta_c**2).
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
        """First derivative B'(S)."""

        return self.derivative_n(1, S)

    def second_derivative(self, S: float) -> float:
        """Second derivative B''(S)."""

        return self.derivative_n(2, S)

    def T(
        self,
        S: float,
        S_0: float,
        delta_0: float,
        nmax: int = 5,
    ) -> float:
        """
        Taylor approximation of the barrier:

            T(S|S_0, delta_0) =
                sum_{n=0}^{nmax} (S_0-S)^n / n! * B^(n)(S)
                - delta_0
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
