"""Jenkins et al. unconditional first-crossing fit."""

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma, gammainc


@dataclass(frozen=True)
class JenkinsFunction:
    """
    Jenkins et al. (2001) unconditional first-crossing distribution and
    collapsed-fraction fit.

    This fit is unnormalized by default.

    Parameters
    ----------
    A : float, default=0.315
        Overall amplitude.
    b : float, default=0.61
        Offset in the logarithmic variance variable.
    c : float, default=3.8
        Exponent of the absolute logarithmic variable.
    """

    A: float = 0.315
    b: float = 0.61
    c: float = 3.8

    def __post_init__(self) -> None:
        """
        Validate the fit parameters.

        Raises
        ------
        ValueError
            If ``A`` is negative or ``c`` is non-positive.
        """
        if self.A < 0.0 or self.c <= 0.0:
            raise ValueError("A must be non-negative and c must be positive.")

    def _w(self, S: float) -> float:
        """Return the shifted logarithmic inverse-variance variable."""
        return self.b - 0.5 * np.log(S)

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

        w = self._w(S)
        return float(
            self.A / (2.0 * S) * np.exp(-abs(w) ** self.c)
        )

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
            Unconditional collapsed fraction integrated from zero to ``S``,
            or zero when ``S <= 0``.
        """
        if S <= 0.0:
            return 0.0

        shape = 1.0 / self.c
        w = self._w(S)
        return float(
            self.A
            * gamma(shape)
            / self.c
            * (1.0 - np.sign(w) * gammainc(shape, abs(w) ** self.c))
        )
