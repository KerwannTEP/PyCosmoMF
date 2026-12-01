"""Sheth-Tormen halo accretion rate probability."""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad

from ..constants.cosmology import Cosmology
from ..constants.numerical import DELTA_C
from ..crossing_laws.sheth_tormen import ShethTormenFunction
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike


@dataclass(frozen=True)
class ShethTormenHaloAccretionRate:
    """
    Sheth-Tormen halo accretion rate.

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
        object.__setattr__(self, "crossing", ShethTormenFunction(a=self.a, beta=self.beta, gamma=self.gamma, delta_c=self.delta_c, nmax=self.nmax, p=self.p, cosmology=self.power.cosmology))
    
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

    def d2R_dz1dS1(self,
        S1: float,
        z1: float,
        S2: float,
        epsz: float = 1e-5,
    ) -> float:
        """
        Evaluate the ST analytic instantaneous rate per unit redshift and present-day variance.

        The conditional small-redshift limit is evaluated analytically using
        the ST expression. The barrier derivative with respect to redshift is
        computed numerically, as in the redshift formulation of the rate.

        Parameters
        ----------
        S1 : float
            Initial present-day density variance S1 = S(M1,z=0).
        z1 : float
            Initial redshift.
        S2 : float
            Final present-day density variance S2 = S(M2,z=0).
        epsz : float, default=1e-5
            Step used for the numerical redshift derivative of the barrier.
        
        Returns
        -------
        float
            Instantaneous probability of transitioning, or zero when ``S1 <= 0``
            or ``S2 <= S1``.

        """
        
        if S1 <= 0.0 or S2 <= S1:
            return 0.0

        growth = self.cosmology.growth_factor(z1)
        barrier = self.crossing.barrier
        barrier1 = barrier.barrier_z(S1, z1, self.cosmology)
        barrier2 = barrier.barrier_z(S2, z1, self.cosmology)
        dbarrier_dz = (
            barrier.barrier_z(S1, z1 + epsz, self.cosmology)
            - barrier.barrier_z(S1, z1 - epsz, self.cosmology)
        ) / (2.0 * epsz)

        delta_s = S2 - S1
        exponent = -(
            S2 * barrier1 - S1 * barrier2
        ) ** 2 / (2.0 * S1 * S2 * delta_s)
        return (
            abs(dbarrier_dz)
            / math.sqrt(2.0 * math.pi)
            * barrier.T(S1 * growth**2, 0.0, 0.0, self.nmax)
            / barrier.T(S2 * growth**2, 0.0, 0.0, self.nmax)
            * (S2 / (S1 * delta_s)) ** 1.5
            * math.exp(exponent)
        )
    
    def d2R_dlnadlndM(self,
        M1: float,
        z1: float,
        M2: float,
        epsz: float = 1e-5,
    ) -> float:
        """
        Evaluate the instantaneous probability of transitioning forward in time from M2 to M1 at redshift z1, per unit ln(a), in the present-day density convention.

        Parameters
        ----------
        M1 : float
            Mass of the halo at z1 in Msun.
        z1 : float
            Initial redshift.
        M2 : float
            Mass of the progenitor halo at z1 in Msun.
        epsz : float, default=1e-5
            Relative step for the numerical derivative.
        
        Returns
        -------
        float
            Instantaneous probability of transitioning.
            
        Raises
        ------
        ValueError
            If ``M2 > M1``.

        """
        
        dM = M1 - M2
        
        if M2 > M1:
            raise ValueError("M2 must be less than or equal to M1.")
        
        S1, dS1dM1 = self._variance_and_derivative(M1)
        S2, _dS2dM2 = self._variance_and_derivative(M2)
        
        d2RdzdS1 = self.d2R_dz1dS1(S1, z1, S2, epsz)
        
        # d/da = dz/da d/dz = -1/a^2 d/dz
        # d/dlna = da/dlna d/da = 1/(dlna/da) d/da = a d/da
        # d/dlna = a d/da = a (-1/a^2) d/dz = -1/a d/dz
        
        # d/dlndM = ddM/dlndM d/ddM = 1/(dlndM/ddM) d/ddM = dM d/ddM
        # d/ddM = dM1/ddM d/dM1 = 1/(ddM/dM1) d/dM1 = d/dM1
        # d/dM1 = dS1/dM1 d/dS1
        # d/dlndM = dM dS1/dM1 d/dS1
        
        a1 = 1/(z1+1)
        
        d2RdlnadlndM = dM * abs(dS1dM1) * 1/a1 * d2RdzdS1
        return d2RdlnadlndM

    
        
    def halo_mass_accretion_rate(self,
        z1: float,
        M2: float,
        x_min: float = 1e-3,
        x_max: float = 1e6,
        epsz: float = 1e-5,
        epsabs: float = 1e-5,
        epsrel: float = 1e-5,
    ) -> float:
        """
        Evaluate the total mass accretion rate at redshift z1, for a progenitor with mass M2, per unit halo mass.
        Multiply by H(z) (see constants.cosmology.H_Myr(z) function) to obtain a physical rate per unit time and unit mass.

        Parameters
        ----------
        z1 : float
            Initial redshift.
        M2 : float
            Mass of the progenitor halo in Msun.
        epsz : float, default=1e-5
            Relative step for the numerical derivative.
        epsabs : float, default=1e-5
            Absolute tolerance for numerical integration.
        epsrel : float, default=1e-5
            Relative tolerance for numerical integration.
        x_min, x_max : float
            Integration limits in x = ΔM/M2. The integrand scales as x^(1/2)
            for x -> 0 and is exponentially suppressed for large x.
            
        
        Returns
        -------
        float
            Total mass accretion rate at redshift z1, per unit halo mass.

        """
        
        # M2 < M1
        # 0 < dM=M1-M2 < M1
        # 0 < x=dM/M2 < M1/M2
        # x = M1/M2-1
        # M1 = M2 * (1 + x)
        # int dlndM dM d2R/dlnadlndM
        # = int (dln(dM/M2)) dM d2R/dlnadlndM
        # = int (dlnx) dM d2R/dlnadlndM     
    
        result, _error = quad(
                    lambda lnx: (M2*np.exp(lnx)) * self.d2R_dlnadlndM(M2 * (1 + np.exp(lnx)), z1, M2, epsz),
                    np.log(x_min),
                    np.log(x_max),
                    epsabs=epsabs,
                    epsrel=epsrel,
                )
        
        return result/M2
    