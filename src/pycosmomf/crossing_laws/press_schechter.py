
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from ..constants.cosmology import PLANCK2018, Cosmology
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PressSchechterFunction:
    """
    Exact first-crossing distributions for the constant Press-Schechter barrier.

    The barrier is ``B(S) = delta_c``.

    Parameters
    ----------
    delta_c : float, default=DELTA_C
        Critical overdensity.
    cosmology : Cosmology, default=PLANCK2018
            Cosmological parameters used to compute and normalize the spectrum.
    """

    delta_c: float = DELTA_C
    cosmology: Cosmology = PLANCK2018

    def __call__(self, S: float, S0: float, delta0: float) -> float:
        """
        Evaluate the conditional first-crossing distribution in the redshift-z convention.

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

        ddelta = self.delta_c - delta0

        dS = S - S0

        return (
            ddelta / np.sqrt(2.0 * np.pi * dS**3)
            * np.exp(-ddelta**2 / (2.0 * dS))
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
            If ``z2 < z1``.
        """
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        cosmology = self.cosmology if cosmology is None else cosmology
        Dz2 = cosmology.growth_factor(z2)
        Dz1 = cosmology.growth_factor(z1)
        ratio = Dz2/Dz1
        
        S2_z2 = S2
        S1_z2 = S1 * ratio**2
        
        delta1_z2 = self.delta_c * ratio
        
        return self.f(S2_z2, S1_z2, delta1_z2)

    def fcoll(self, S: float, S0: float, delta0: float) -> float:
        """
        Evaluate the conditional collapsed fraction in the redshift-z convention.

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
            Conditional collapsed fraction, or zero when ``S <= S0``.
        """

        if S <= S0:
            return 0.0

        ddelta = self.delta_c - delta0

        dS = S - S0

        return erfc(ddelta / np.sqrt(2.0 * dS))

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
            If ``z2 < z1``.
        """
        if z2 < z1:
            raise ValueError("z2 must be greater than or equal to z1.")

        cosmology = self.cosmology if cosmology is None else cosmology
        Dz2 = cosmology.growth_factor(z2)
        Dz1 = cosmology.growth_factor(z1)
        ratio = Dz2/Dz1
        
        S2_z2 = S2
        S1_z2 = S1 * ratio**2
        
        delta1_z2 = self.delta_c * ratio
        
        return self.fcoll(S2_z2, S1_z2, delta1_z2)

    def f_unconditional(self, S: float) -> float:
        """
        Evaluate the unconditional first-crossing distribution in the redshift-z convention.

        Parameters
        ----------
        S : float
            Density variance at redshift z.

        Returns
        -------
        float
            Unconditional first-crossing distribution, or zero when ``S <= 0``.
        """

        if S <= 0:
            return 0.0

        return (
            self.delta_c / np.sqrt(2.0 * np.pi * S**3)
            * np.exp(-self.delta_c**2 / (2.0 * S))
        )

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

        if S <= 0:
            return 0.0

        return erfc(self.delta_c / np.sqrt(2.0 * S))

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
        epsabs: float = 1e-5,
        epsrel: float = 1e-5,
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
        epsabs : float, default=1e-5
            Absolute tolerance for numerical integration.
        epsrel : float, default=1e-5
            Relative tolerance for numerical integration.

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

        return self.fcoll(S_z, S0_z, delta0_z, epsabs=epsabs, epsrel=epsrel)
        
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