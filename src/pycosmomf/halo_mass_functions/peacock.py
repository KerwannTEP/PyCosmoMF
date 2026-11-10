"""Peacock halo mass functions."""

import math
from dataclasses import dataclass, field

from ..constants.cosmology import Cosmology
from ..crossing_laws.peacock import PeacockFunction
from ..density import DEFAULT_POWER_SPECTRUM
from ._types import _PowerSpectrumLike


@dataclass(frozen=True)
class PeacockHaloMassFunction:
    """
    Unconditional Peacock halo mass function.

    Parameters
    ----------
    crossing : PeacockFunction, default=PeacockFunction()
        Unconditional first-crossing law.
    power : power-spectrum provider, default=DEFAULT_POWER_SPECTRUM
        Provider of ``cosmology``, ``sigma(R)``, and ``dsigma_dR``.
        The default uses the Eisenstein-Hu no-wiggle spectrum with Planck 2018.

    Notes
    -----
    This model provides only the unconditional mass function.
    """

    crossing: PeacockFunction = field(default_factory=PeacockFunction)
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM

    # ------------------------------ cosmology --------------------------------
    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology associated with the power-spectrum provider."""
        return self.power.cosmology

    @property
    def rho_m(self) -> float:
        """Return the mean comoving matter density in solar masses per Mpc^3."""
        return self.cosmology.rho_m_0

    def mass_to_radius(self, M: float) -> float:
        """Return the comoving top-hat radius enclosing mass ``M`` in Mpc."""
        return (3.0 * M / (4.0 * math.pi * self.rho_m)) ** (1.0 / 3.0)

    def _variance_and_derivative(self, M: float) -> tuple[float, float]:
        """Return the variance ``S(M)`` and its mass derivative ``dS/dM``."""
        R = self.mass_to_radius(M)
        sigma = self.power.sigma(R)
        dsigma_dR = self.power.dsigma_dR(R)

        S = sigma**2
        dS_dM = 2.0 * sigma * dsigma_dR * R / (3.0 * M)
        return S, dS_dM

    def dndM_unconditional(self, M: float) -> float:
        """
        Unconditional Peacock halo mass function (UMF/HMF).

        Parameters
        ----------
        M : float
            Halo mass in Msun.

        Returns
        -------
        float
            Number density per unit mass in ``Mpc**-3 Msun**-1``.
        """
        S, dS_dM = self._variance_and_derivative(M)
        f = self.crossing.f_unconditional(S)
        return self.rho_m / M * f * abs(dS_dM)
