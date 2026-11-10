"""Peacock unconditional first-crossing fit."""

from dataclasses import dataclass

import numpy as np

from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PeacockFunction:
    """
    Peacock (2007) unconditional collapsed-fraction and first-crossing fit.

    Parameters
    ----------
    a : float, default=1.529
        Coefficient in the collapsed-fraction denominator.
    b : float, default=0.704
        Power-law exponent in the collapsed-fraction denominator.
    c : float, default=0.412
        Exponential cutoff coefficient.
    delta_c : float, default=DELTA_C
        Critical overdensity used to define peak height.
    """

    a: float = 1.529
    b: float = 0.704
    c: float = 0.412
    delta_c: float = DELTA_C

    def __post_init__(self) -> None:
        """
        Validate the fit parameters.

        Raises
        ------
        ValueError
            If ``a`` or ``c`` is negative, ``b`` is non-positive, or
            ``delta_c`` is non-positive.
        """
        if self.a < 0.0 or self.b <= 0.0 or self.c < 0.0:
            raise ValueError("a and c must be non-negative and b must be positive.")
        if self.delta_c <= 0.0:
            raise ValueError("delta_c must be positive.")

    def fcoll_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional collapsed fraction.

        Parameters
        ----------
        S : float
            Density variance.

        Returns
        -------
        float
            Unconditional collapsed fraction, or zero when ``S <= 0``.
        """
        if S <= 0.0:
            return 0.0

        nu = self.delta_c / np.sqrt(S)
        return float(
            np.exp(-self.c * nu**2) / (1.0 + self.a * nu**self.b)
        )

    def f_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional first-crossing distribution.

        Parameters
        ----------
        S : float
            Density variance.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """
        if S <= 0.0:
            return 0.0

        nu = self.delta_c / np.sqrt(S)
        denominator = 1.0 + self.a * nu**self.b
        numerator = (
            2.0 * self.c * nu * denominator
            + self.a * self.b * nu ** (self.b - 1.0)
        )
        return float(
            nu
            / (2.0 * S)
            * numerator
            / denominator**2
            * np.exp(-self.c * nu**2)
        )
