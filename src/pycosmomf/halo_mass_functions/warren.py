"""Warren halo mass functions."""

import math
from dataclasses import dataclass, field

from ..constants.cosmology import Cosmology
from ..crossing_laws.warren import WarrenFunction
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike


@dataclass(frozen=True)
class WarrenHaloMassFunction:
    """
    Unconditional Warren halo mass function.

    The default parameters for the fit are taken from Warren et al. (2006).

    Parameters
    ----------
    A : float, default=0.184
        Overall amplitude.
    B : float, default=2.325 
        Amplitude of the power-law term.
    C : float, default=1.625
        Power-law exponent.
    D : float, default=1.198
        Exponential cutoff parameter.
        
    power : power-spectrum provider, default=DEFAULT_POWER_SPECTRUM
        Provider of ``cosmology``, ``sigma(R)``, and ``dsigma_dR``.
        The default uses the Eisenstein-Hu no-wiggle spectrum with Planck 2018.

    Notes
    -----
    This model provides only the unconditional mass function.
    """

    A: float = 0.184
    B: float = 2.325 
    C: float = 1.625
    D: float = 1.198
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM
    crossing: WarrenFunction = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'crossing', WarrenFunction(A=self.A, B=self.B, C=self.C, D=self.D))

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

    def _variance_and_derivative(self, M: float, z: float = 0.0) -> tuple[float, float]:
        """Return the variance ``S(M)`` and its mass derivative ``dS/dM`` at redshift z."""
        R = self.mass_to_radius(M)
        sigma = self.power.sigma(R, z)
        dsigma_dR = self.power.dsigma_dR(R, z)

        S = sigma**2
        dS_dM = 2.0 * sigma * dsigma_dR * R / (3.0 * M)
        return S, dS_dM

    def dndM_unconditional(self, M: float, z: float = 0.0) -> float:
        """
        Unconditional Warren halo mass function (UMF/HMF)  at redshift z.

        Parameters
        ----------
        M : float
            Halo mass in Msun.
        z : float, default=0.0
            Redshift.

        Returns
        -------
        float
            Number density per unit mass in at redshift z ``Mpc**-3 Msun**-1``.
        """
        S, dS_dM = self._variance_and_derivative(M, z)
        f = self.crossing.f_unconditional(S)
        return self.rho_m / M * f * abs(dS_dM)
