"""Barkana-Loeb halo mass functions."""

import math
from dataclasses import dataclass

from ..constants.cosmology import Cosmology
from ..crossing_laws.barkana_loeb import BarkanaFunction
from ..density.density_fluctuations_planck2018 import PLANCK2018_FIT
from ._types import _PowerSpectrumLike


@dataclass(frozen=True)
class BarkanaHaloMassFunction:
    """
    Conditional Barkana–Loeb halo mass function.

    Parameters
    ----------
    crossing : BarkanaFunction, default=BarkanaFunction()
        Conditional first-crossing law.
    power : power-spectrum provider, default=PLANCK2018_FIT
        Provider of ``cosmology``, ``sigma(R)``, and ``dsigma_dR``.
        ``EH98PowerSpectrum`` supports a chosen cosmology; the Planck 2018 fit
        is specific to Planck 2018.

    Notes
    -----
    This model provides only the conditional mass function.
    """

    crossing: BarkanaFunction = BarkanaFunction()
    power: _PowerSpectrumLike = PLANCK2018_FIT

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
        """Return the comoving top-hat radius in Mpc enclosing mass ``M`` in solar masses."""
        return (3.0 * M / (4.0 * math.pi * self.rho_m)) ** (1.0 / 3.0)

    def _variance_and_derivative(self, M: float) -> tuple[float, float]:
        """Return the variance ``S(M)`` and its mass derivative ``dS/dM``."""

        R = self.mass_to_radius(M)

        sigma = self.power.sigma(R)
        dsigma_dR = self.power.dsigma_dR(R)

        S = sigma**2
        dS_dM = 2.0 * sigma * dsigma_dR * R / (3.0 * M)

        return S, dS_dM

    def dndM_conditional(
        self,
        M: float,
        M0: float,
        delta0: float,
    ) -> float:
        """
        Conditional Barkana-Loeb halo mass function (CMF).

        Parameters
        ----------
        M : float
            Halo mass in Msun.
        M0 : float
            Mass of the conditioning region in Msun.
        delta0 : float
            Linear overdensity of the conditioning region.

        Returns
        -------
        float
            Conditional number density per unit mass in
            ``Mpc**-3 Msun**-1``.
        """

        S, dS_dM = self._variance_and_derivative(M)
        S0, _ = self._variance_and_derivative(M0)

        f = self.crossing.f(S, S0, delta0)

        return self.rho_m / M * f * abs(dS_dM)
