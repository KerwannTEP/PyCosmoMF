"""Sheth-Tormen halo formation time probability."""

from dataclasses import dataclass, field

from scipy.integrate import quad

from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike
from ..halo_mass_functions.sheth_tormen import ShethTormenHaloMassFunction
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class ShethTormenHaloFormationTime:
    """
    Sheth-Tormen halo formation time.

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
    halo: ShethTormenHaloMassFunction = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "halo", ShethTormenHaloMassFunction(a=self.a, beta=self.beta, gamma=self.gamma, delta_c=self.delta_c, nmax=self.nmax, p=self.p, power=self.power))
    
    def probability_formation(
        self,
        z2: float,
        M1: float,
        z1: float,
        epsabs: float = 1e-5,
        epsrel: float = 1e-5,
        maxiter: int = 100,
    ) -> float:
        """
        Probability that a halo of mass M1 at z1 has formed at a redshift greater than z2.
        In practice, this is the cumulative probability that a halo of mass M1 at redshift z1
        has a progenitor in the mass M2 in the range M1/2 < M2 < M1, at redshift z2.

        Parameters
        ----------
        z2 : float
            Redshift of the halo of mass M2.
        M1 : float
            Earlier halo mass M1 in Msun.
        z1 : float
            Redshift of the halo of mass M1.
        epsabs : float, default=1e-5
            Absolute tolerance for numerical integration.
        epsrel : float, default=1e-5
            Relative tolerance for numerical integration.
        maxiter : int, default=100
            Maximum number of iterations for the numerical integration.

        Returns
        -------
        float
            Probability of formation of that a halo of mass M1 at redshift z1 has formed at z2.
            
        Raises
        ------
        ValueError
            If ``z2 < z1``.
        """
        
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        result, _ = quad(
            lambda M2: self.halo.dNdM_progenitors(M2, z2, M1, z1),
            M1/2,
            M1,
            epsabs=epsabs,
            epsrel=epsrel,
            limit=maxiter,
        )

        return result

    def differential_probability_formation(
        self,
        a2: float,
        M1: float,
        a1: float,
        epsa: float = 1e-2,
        epsabs: float = 1e-4,
        epsrel: float = 1e-4,
        maxiter: int = 100,
    ) -> float:
        """
        Differential probability that a halo of mass M1 at growth factor a1 has formed at a2, w.r.t. a2.

        Parameters
        ----------
        a2 : float
            Growth factor of the halo of mass M2.
        M1 : float
            Earlier halo mass M1 in Msun.
        a1 : float
            Growth factor of the halo of mass M1.
        epsa : float, default=1e-3
            Relative step for the numerical derivative.
        epsabs : float, default=1e-5
            Absolute tolerance for numerical integration.
        epsrel : float, default=1e-5
            Relative tolerance for numerical integration.
        maxiter : int, default=100
            Maximum number of iterations for the numerical integration.

        Returns
        -------
        float
            Differential probability of formation of that a halo of mass M1 at growth factor a1 has formed at a2.
            
        Raises
        ------
        ValueError
            If ``a2 > a1``.
        """
        
        if a1 <= 0.0 or a2 <= 0.0:
            raise ValueError("a1 and a2 must be positive.")
        if a2 > a1:
            raise ValueError("a2 must be smaller than or equal to a1.")
        if not 0.0 < epsa < 1.0:
            raise ValueError("epsa must be greater than zero and less than one.")
        
        if a2 * (1.0 + epsa) >= 1.0:
            a2_p = a2
            a2_m = a2 * (1.0 - epsa)
        else:
            a2_p = a2 * (1.0 + epsa)
            a2_m = a2 * (1.0 - epsa)
        
        z1 = 1.0 / a1 - 1.0
        z2_p = 1.0 / a2_p - 1.0
        z2_m = 1.0 / a2_m - 1.0
        
        P_p = self.probability_formation(z2_p, M1, z1, epsabs, epsrel, maxiter)
        P_m = self.probability_formation(z2_m, M1, z1, epsabs, epsrel, maxiter)
        
        return (P_p - P_m) / (a2_p - a2_m)