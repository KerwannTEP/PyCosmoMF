
from dataclasses import dataclass, field
from math import factorial

import numpy as np
from scipy.special import erfc, gamma, gammaincc

from ..barriers.sheth_tormen import ShethTormenBarrier
from ..constants.cosmology import PLANCK2018, Cosmology
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class ShethTormenFunction:
    """
    Sheth-Tormen (ST02) first-crossing and collapsed-fraction approximations.

    The conditional first-crossing distribution uses a Taylor expansion of
    the barrier. The conditional collapsed fraction combines a secant
    approximation with a first-order curvature correction.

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
    cosmology : Cosmology, default=PLANCK2018
            Cosmological parameters used to compute and normalize the spectrum.
    """

    a: float = 0.707
    beta: float = 0.485
    gamma: float = 0.615
    delta_c: float = DELTA_C
    nmax: int = 5
    p: float = 0.3
    cosmology: Cosmology = PLANCK2018
    
    barrier: ShethTormenBarrier = field(init=False) 

    def __post_init__(self):
        """
        Validate the Taylor order and exponent parameter.

        Raises
        ------
        ValueError
            If ``nmax < 0`` or ``p`` is outside ``[0, 0.5)``.
        """
        if self.nmax < 0:
            raise ValueError("nmax must be non-negative.")
        
        if not 0.0 <= self.p < 0.5:
            raise ValueError("p must satisfy 0 <= p < 1/2.")
        
        barrier = ShethTormenBarrier(
            a=self.a,
            beta=self.beta,
            gamma=self.gamma,
            delta_c=self.delta_c,
        )
        object.__setattr__(self, "barrier", barrier)


    def __call__(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """
        Evaluate the conditional ST02 first-crossing distribution in the redshift-z convention.

        Parameters
        ----------
        S : float
            Final density variance at redshift z.
        S0 : float
            Initial density variance at redshift z.
        delta0 : float
            Initial overdensity at redshift z.

        Returns
        -------
        float
            Conditional first-crossing distribution, or zero when ``S <= S0``.
        """

        if S <= S0:
            return 0.0

        dS = S - S0
        B = self.barrier(S)

        # Taylor expansion of the barrier around S
        T = B - delta0

        for n in range(1, self.nmax + 1):
            T += (
                (S0 - S)**n
                / factorial(n)
                * self.barrier.derivative_n(n, S)
            )

        return (
            abs(T)
            / np.sqrt(2.0 * np.pi * dS**3)
            * np.exp(-(B - delta0)**2 / (2.0 * dS))
        )
        
    f = __call__

    def f_double_barrier(
        self,
        S2: float,
        z2: float,
        S1: float,
        z1: float,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional two-barrier first-crossing distribution in the redshift-z2 convention.
        The variances taken as input are measured at their respective redshifts, and the function internally converts them to the same redshift-z2 convention.

        Parameters
        ----------
        S2 : float
            Final density variance, measured at redshift z2. S2 = S(M2,z2) = S(M2,z=0) D(z2)^2
        z2 : float
            Final redshift.
        S1 : float
            Initial density variance, measured at redshift z1. S1 = S(M1,z1) = S(M1,z=0) D(z1)^2
        z1 : float
            Initial redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.

        Returns
        -------
        float
            Conditional two-barrier first-crossing distribution, or zero when ``S2(z2) <= S1(z2)``.

        Raises
        ------
        ValueError
            If z2 < z1, or if the target barrier is not above
            the initial barrier over the relevant variance interval.
        """
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        cosmology = self.cosmology if cosmology is None else cosmology
        Dz2 = cosmology.growth_factor(z2)
        Dz1 = cosmology.growth_factor(z1)
        ratio = Dz2/Dz1
        
        S2_z2 = S2
        S1_z2 = S1 * ratio**2
        
        delta1_z2 = self.barrier(S1) * ratio
        
        # Check barrier ordering at S1_z2.
        # For the standard ST barrier (gamma > 1/2, beta > 0),
        # this endpoint check guarantees ordering over [0, S1_z2].
        B_target = self.barrier(S1_z2)
        B_initial = delta1_z2

        if B_target <= B_initial:
            raise ValueError(
                "Invalid barrier ordering: the target barrier is not "
                "above the initial barrier at S1_z2."
            )
        
        return self.f(S2_z2, S1_z2, delta1_z2)

    def f_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional ST02 first-crossing distribution in the redshift-z convention.

        Parameters
        ----------
        S : float
            Density variance at redshift z.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """

        if S <= 0.0:
            return 0.0
        
        Anorm = 1.0 / (1.0 + 2.0**(-self.p) * gamma(0.5 - self.p) / np.sqrt(np.pi))
        a = self.barrier.a
        delta_c = self.barrier.delta_c
        
        return (Anorm
                * np.sqrt(a / (2.0 * np.pi))
                * (1.0 + (S / (a * delta_c**2))**self.p)
                * delta_c / S**1.5
                * np.exp(-a * delta_c**2 / (2.0 * S)))
            
    def _fcoll_secant(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """Conditional collapsed fraction using a secant barrier in the redshift-z convention."""

        dS = S - S0

        if dS <= 0.0:
            return 0.0

        A = self.barrier(S0) - delta0

        if A <= 0.0:
            return 1.0

        b = (self.barrier(S) - self.barrier(S0)) / dS

        term1 = np.exp(-2.0 * A * b) * erfc(
            (A - b * dS) / np.sqrt(2.0 * dS)
        )

        term2 = erfc(
            (A + b * dS) / np.sqrt(2.0 * dS)
        )

        return 0.5 * (term1 + term2)

    def _delta_fcoll_curvature(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """First-order correction due to barrier curvature in the redshift-z convention."""

        L = S - S0

        if L <= 0.0:
            return 0.0

        # Initial distance to the barrier and secant slope
        A = self.barrier(S0) - delta0
        b = (self.barrier(S) - self.barrier(S0)) / L

        if A <= 0.0:
            return 0.0

        # Midpoint-matched quadratic curvature
        Bmid = self.barrier(S0 + L / 2.0)

        q = 4.0 / L**2 * (
            Bmid
            - 0.5 * (self.barrier(S0) + self.barrier(S))
        )

        # Parameters of the analytical integrals
        u = A / np.sqrt(2.0 * L)
        v = b * np.sqrt(L / 2.0)
        k = A * b

        # Exponential factors
        term1 = np.exp(-2.0 * k) * erfc(u - v)
        term2 = erfc(u + v)

        # Scaled integrals
        Jm_scaled = (
            np.sqrt(np.pi) / (np.sqrt(2.0) * A)
            * (term1 + term2)
        )

        Jp_scaled = (
            np.sqrt(np.pi) / (np.sqrt(2.0) * b)
            * (term1 - term2)
        )

        J3_scaled = (
            Jp_scaled
            + A**2 * Jm_scaled
            - 2.0 * np.sqrt(L)
            * np.exp(-k - u**2 - v**2)
        ) / b**2

        # First-order curvature correction
        deltaF = -A * q / np.sqrt(2.0 * np.pi) * (
            A * L * Jm_scaled
            + (b * L - A) * Jp_scaled
            - b * J3_scaled
        )

        return deltaF

    def fcoll(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """
        Evaluate the conditional collapsed fraction in the redshift-z convention.

        Combines the secant-barrier approximation with a first-order
        curvature correction.

        Parameters
        ----------
        S : float
            Final density variance at redshift z.
        S0 : float
            Initial density variance at redshift z.
        delta0 : float
            Initial overdensity at redshift z.

        Returns
        -------
        float
            Conditional collapsed fraction, clipped to the interval [0, 1].
        """

        L = S - S0

        if L <= 0.0:
            return 0.0

        A = self.barrier(S0) - delta0

        if A <= 0.0:
            return 1.0

        Fsec = self._fcoll_secant(S, S0, delta0)

        deltaF = self._delta_fcoll_curvature(
            S, S0, delta0
        )

        return float(np.clip(Fsec + deltaF, 0.0, 1.0))

    def fcoll_double_barrier(
        self,
        S2: float,
        z2: float,
        S1: float,
        z1: float,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional two-barrier collapsed fraction in the redshift-z2 convention.
        The variances taken as input are measured at their respective redshifts, and the function internally converts them to the same redshift-z2 convention.

        Parameters
        ----------
        S2 : float
            Final density variance, measured at redshift z2. S2 = S(M2,z2) = S(M2,z=0) D(z2)^2
        z2 : float
            Final redshift.
        S1 : float
            Initial density variance, measured at redshift z1. S1 = S(M1,z1) = S(M1,z=0) D(z1)^2
        z1 : float
            Initial redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.
       
        Returns
        -------
        float
            Conditional two-barrier collapsed fraction, or zero when ``S2(z2) <= S1(z2)``.

        Raises
        ------
        ValueError
            If z2 < z1, or if the target barrier is not above
            the initial barrier over the relevant variance interval.
        """
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        cosmology = self.cosmology if cosmology is None else cosmology
        Dz2 = cosmology.growth_factor(z2)
        Dz1 = cosmology.growth_factor(z1)
        ratio = Dz2/Dz1
        
        S2_z2 = S2
        S1_z2 = S1 * ratio**2
        
        delta1_z2 = self.barrier(S1) * ratio
        
        # Check barrier ordering at S1_z2.
        # For the standard ST barrier (gamma > 1/2, beta > 0),
        # this endpoint check guarantees ordering over [0, S1_z2].
        B_target = self.barrier(S1_z2)
        B_initial = delta1_z2

        if B_target <= B_initial:
            raise ValueError(
                "Invalid barrier ordering: the target barrier is not "
                "above the initial barrier at S1_z2."
            )
        
        return self.fcoll(S2_z2, S1_z2, delta1_z2)

    def fcoll_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional collapsed fraction in the redshift-z convention.

        Parameters
        ----------
        S : float
            Density variance at redshift z.

        Returns
        -------
        float
            Unconditional collapsed fraction, or zero when ``S <= 0``.
        """

        if S <= 0.0:
            return 0.0
 
        a = self.barrier.a
 
        Anorm = 1.0 / (1.0 + 2.0**(-self.p) * gamma(0.5 - self.p) / np.sqrt(np.pi))
        u = a * self.barrier.delta_c**2 / (2.0 * S)
 
        # Gamma(1/2 - p, u): upper incomplete gamma, unregularized
        Gnum = gammaincc(0.5 - self.p, u) * gamma(0.5 - self.p)
 
        return Anorm * (erfc(np.sqrt(u)) + 2.0**(-self.p) * Gnum / np.sqrt(np.pi))

    def f_0(
        self,
        S: float,
        S0: float,
        delta0: float,
        z: float = 0.0,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional first-crossing distribution in the present-day convention.

        The variance and initial overdensity are rescaled to the redshift-z convention:
        ``f0(S|S0,delta0) = f(S*D(z)**2|S0*D(z)**2, delta0*D(z)) * D(z)**2``.

        Parameters
        ----------
        S : float
            Present-day density variance ``S = S(z=0)``.
        S0 : float
            Present-day initial density variance ``S = S(M_0,z=0)``.
        delta0 : float
            Present-day initial overdensity.
        z : float, default=0.0
            Redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.

        Returns
        -------
        float
            Conditional first-crossing distribution, or zero when ``S <= S0``.
        """
        cosmology = self.cosmology if cosmology is None else cosmology
        growth = cosmology.growth_factor(z)
        S_z = S * growth**2
        S0_z = S0 * growth**2
        delta0_z = delta0 * growth

        return self.f(S_z, S0_z, delta0_z) * growth**2
        
    def fcoll_0(
        self,
        S: float,
        S0: float,
        delta0: float,
        z: float = 0.0,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional collapsed mass fraction by integration in the present-day density convention.

        Parameters
        ----------
        S : float
            Final present-day variance ``S = S(z=0)``.
        S0 : float
            Initial present-day variance ``S0 = S(M_0,z=0)``.
        delta0 : float
            Initial present-day overdensity.
        z : float, default=0.0
            Redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.

        Returns
        -------
        float
            Conditional collapsed mass fraction in the present-day density convention, or zero when ``S <= S0``.

        Raises
        ------
        ValueError
            When ``S > S0``, if ``S0 < 0`` or ``delta0 >= delta_c/D(z)``.
        """
        cosmology = self.cosmology if cosmology is None else cosmology
        growth = cosmology.growth_factor(z)
        S_z = S * growth**2
        S0_z = S0 * growth**2
        delta0_z = delta0 * growth

        return self.fcoll(S_z, S0_z, delta0_z)
            
    def f_unconditional_0(
        self,
        S: float,
        z: float = 0.0,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the unconditional first-crossing distribution in the present-day convention.

        The variance is rescaled to the redshift-z convention:
        ``f0(S) = f(S*D(z)**2) * D(z)**2``.

        Parameters
        ----------
        S : float
            Present-day density variance ``S = S(z=0)``.
        z : float, default=0.0
            Redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """
        cosmology = self.cosmology if cosmology is None else cosmology
        growth = cosmology.growth_factor(z)
        S_z = S * growth**2
        
        return self.f_unconditional(S_z) * growth**2
            
    def fcoll_unconditional_0(
        self,
        S: float,
        z: float = 0.0,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the unconditional collapsed mass fraction by integration in the present-day density convention.

        Parameters
        ----------
        S : float
            Final present-day variance ``S = S(z=0)``.
        z : float, default=0.0
            Redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.

        Returns
        -------
        float
            Unconditional collapsed mass fraction in the present-day density convention, or zero when ``S <= 0``.

        """

        cosmology = self.cosmology if cosmology is None else cosmology
        growth = cosmology.growth_factor(z)
        S_z = S * growth**2
        
        return self.fcoll_unconditional(S_z)
    
    def f_double_barrier_0(
        self,
        S2: float,
        z2: float,
        S1: float,
        z1: float,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional two-barrier first-crossing distribution in the present-day density convention.

        Parameters
        ----------
        S2 : float
            Final present-day density variance S2 = S(M2,z=0).
        z2 : float
            Final redshift.
        S1 : float
            Initial present-day density variance S1 = S(M1,z=0).
        z1 : float
            Initial redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.

        Returns
        -------
        float
            Conditional two-barrier first-crossing distribution, or zero when ``S2 <= S1``.

        Raises
        ------
        ValueError
            If z2 < z1, or if the target barrier is not above
            the initial barrier over the relevant variance interval.
        """
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        cosmology = self.cosmology if cosmology is None else cosmology
        Dz2 = cosmology.growth_factor(z2)
        Dz1 = cosmology.growth_factor(z1)
        
        S2_z2 = S2 * Dz2**2
        S1_z1 = S1 * Dz1**2
        
        return self.f_double_barrier(S2_z2, z2, S1_z1, z1, cosmology) * Dz2**2
            
    def fcoll_double_barrier_0(
        self,
        S2: float,
        z2: float,
        S1: float,
        z1: float,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional two-barrier collapsed fraction in the present-day density convention.

        Parameters
        ----------
        S2 : float
            Final present-day density variance S2 = S(M2,z=0).
        z2 : float
            Final redshift.
        S1 : float
            Initial present-day density variance S1 = S(M1,z=0).
        z1 : float
            Initial redshift.
        cosmology : Cosmology, optional
            Cosmology used for the growth factors. Defaults to this crossing
            model's cosmology.
        
        Returns
        -------
        float
            Conditional two-barrier collapsed fraction, or zero when ``S2 <= S1``.

        Raises
        ------
        ValueError
            If z2 < z1, or if the target barrier is not above
            the initial barrier over the relevant variance interval.
        """
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        cosmology = self.cosmology if cosmology is None else cosmology
        Dz2 = cosmology.growth_factor(z2)
        Dz1 = cosmology.growth_factor(z1)
        
        S2_z2 = S2 * Dz2**2
        S1_z1 = S1 * Dz1**2
        
        return self.fcoll_double_barrier(S2_z2, z2, S1_z1, z1, cosmology)