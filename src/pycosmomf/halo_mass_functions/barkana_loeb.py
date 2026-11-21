"""Barkana-Loeb halo mass functions."""

import math
from dataclasses import dataclass, field

from ..constants.cosmology import Cosmology
from ..crossing_laws.barkana_loeb import BarkanaFunction
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class BarkanaHaloMassFunction:
    """
    Conditional Barkana–Loeb halo mass function.

    Parameters
    ----------
    A : float, default=0.322
        Sheth-Tormen (2001) normalization parameter.
    a : float, default=0.75
        Sheth-Tormen (2001) parameter.
    q : float, default=0.3
        Sheth-Tormen (2001) exponent parameter.
    delta_c : float, default=DELTA_C
        Critical overdensity.
    power : power-spectrum provider, default=DEFAULT_POWER_SPECTRUM
        Provider of ``cosmology``, ``sigma(R)``, and ``dsigma_dR``.
        The default uses the Eisenstein-Hu no-wiggle spectrum with Planck 2018.

    Notes
    -----
    This model provides only the conditional mass function.
    """
    
    # Sheth-Tormen (2001) parameters
    A: float = 0.322
    a: float = 0.75
    q: float = 0.3
    delta_c: float = DELTA_C
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM
    crossing: BarkanaFunction = field(init=False)
    
    def __post_init__(self):
        object.__setattr__(self, 'crossing', BarkanaFunction(A=self.A, a=self.a, q=self.q, delta_c=self.delta_c))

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

    def _variance_and_derivative(self, M: float, z: float = 0.0) -> tuple[float, float]:
        """Return the variance ``S(M)`` and its mass derivative ``dS/dM`` at redshift z."""

        R = self.mass_to_radius(M)

        sigma = self.power.sigma(R, z)
        dsigma_dR = self.power.dsigma_dR(R, z)

        S = sigma**2
        dS_dM = 2.0 * sigma * dsigma_dR * R / (3.0 * M)

        return S, dS_dM

    def dndM_conditional(
        self,
        M: float,
        M0: float,
        delta0: float,
        z: float = 0.0,
    ) -> float:
        """
        Conditional Barkana-Loeb halo mass function (CMF) at redshift z.

        Parameters
        ----------
        M : float
            Halo mass in Msun.
        M0 : float
            Mass of the conditioning region in Msun.
        delta0 : float
            Linear overdensity of the conditioning region.
        z : float, default=0.0
            Redshift.

        Returns
        -------
        float
            Conditional number density per unit mass at redshift z in
            ``Mpc**-3 Msun**-1``.
        """

        S, dS_dM = self._variance_and_derivative(M, z)
        S0, _ = self._variance_and_derivative(M0, z)

        f = self.crossing.f(S, S0, delta0)

        return self.rho_m / M * f * abs(dS_dM)
