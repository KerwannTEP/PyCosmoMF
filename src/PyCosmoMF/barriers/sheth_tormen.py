import math

from dataclasses import dataclass
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class STBarrier:
    """
    Sheth-Tormen ellipsoidal-collapse barrier (Sheth & Tormen 2001):

        B(S) = sqrt(a) * delta_c * (1 + beta * (S / (a * delta_c**2))**gamma)
    """
    a: float = 0.707
    beta: float = 0.485
    gamma: float = 0.615
    delta_c: float = DELTA_C

    def __call__(self, S):
        x = S / (self.a * self.delta_c**2)
        return self.a**0.5 * self.delta_c * (1 + self.beta * x**self.gamma)

    def derivative(self, S):
        x = S / (self.a * self.delta_c**2)
        return (
            self.a**0.5 * self.delta_c * self.beta * self.gamma
            / (self.a * self.delta_c**2)
            * x**(self.gamma - 1)
        )

    def second_derivative(self, S):
        x = S / (self.a * self.delta_c**2)
        return (
            self.a**0.5 * self.delta_c * self.beta * self.gamma
            * (self.gamma - 1)
            / (self.a * self.delta_c**2)**2
            * x**(self.gamma - 2)
        )

    def T(self, S, S_0, delta_0):
        """
        Fifth-order Taylor approximation:

            T(S|S_0, delta_0) = sum_{n=0}^5 (S_0-S)^n / n! * d^n[B(S)-delta_0] / dS^n
        """
        dS = S_0 - S

        # Zeroth-order term
        result = self(S) - delta_0

        # Higher-order terms (n = 1, ..., 5)
        x = S / (self.a * self.delta_c**2)

        for n in range(1, 6):
            coefficient = math.prod(
                self.gamma - k for k in range(n)
            )

            derivative_n = (
                self.a**0.5 * self.delta_c * self.beta
                * coefficient
                / (self.a * self.delta_c**2)**n
                * x**(self.gamma - n)
            )

            result += dS**n / math.factorial(n) * derivative_n

        return result