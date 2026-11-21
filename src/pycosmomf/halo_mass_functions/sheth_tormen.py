"""Sheth-Tormen halo mass functions."""

import math
from dataclasses import dataclass, field

from ..constants.cosmology import Cosmology
from ..crossing_laws.sheth_tormen import ShethTormenFunction
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class ShethTormenHaloMassFunction:
    """
    Conditional and unconditional Sheth-Tormen halo mass functions.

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
    nmax : int, default=5
        Highest derivative order used in the Taylor approximation.
    p : float, default=0.3
        Exponent parameter for the unconditional distribution.
    power : power-spectrum provider, default=DEFAULT_POWER_SPECTRUM
        Provider of ``cosmology``, ``sigma(R)``, and ``dsigma_dR``.
        The default uses the Eisenstein-Hu no-wiggle spectrum with Planck 2018.
    """

    a: float = 0.707
    beta: float = 0.485
    gamma: float = 0.615
    delta_c: float = DELTA_C
    nmax: int = 5
    p: float = 0.3
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM
    crossing: ShethTormenFunction = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'crossing', ShethTormenFunction(a=self.a, beta=self.beta, gamma=self.gamma, delta_c=self.delta_c, nmax=self.nmax, p=self.p, cosmology=self.power.cosmology))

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

    def dndM_unconditional(self, M: float, z: float = 0.0) -> float:
        """
        Unconditional Sheth-Tormen halo mass function (UMF/HMF)  at redshift z.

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

    def dndM_conditional(
        self,
        M: float,
        M0: float,
        delta0: float,
        z: float = 0.0,
    ) -> float:
        """
        Conditional Sheth-Tormen halo mass function (CMF) at redshift z.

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

    def dNdM_progenitors(
        self,
        M2: float,
        z2: float,
        M1: float,
        z1: float,
    ) -> float:
        """
        Conditional two-barrier halo mass function (CMF).
        It indicates the number of halos of mass M2 at redshift z2 that partition a halo of mass M1 at redshift z1, per unit mass of M2.

        Parameters
        ----------
        M2 : float
            Halo mass M2 in Msun.
        z2 : float
            Redshift of the halo of mass M2.
        M1 : float
            Earlier halo mass M1 in Msun.
        z1 : float
            Redshift of the halo of mass M1.

        Returns
        -------
        float
            Conditional number of halos per unit mass in
            ``Msun**-1``.
        """

        S2_z2, dS2_dM2_z2 = self._variance_and_derivative(M2, z2)
        S1_z1, _ = self._variance_and_derivative(M1, z1)

        f = self.crossing.f_double_barrier(
            S2_z2,
            z2,
            S1_z1,
            z1,
            cosmology=self.cosmology,
        )

        return M1 / M2 * f * abs(dS2_dM2_z2)
