
from dataclasses import dataclass, field

import numpy as np
from scipy.special import erfc

from ..barriers.linear import LinearBarrier
from ..constants.cosmology import PLANCK2018, Cosmology


@dataclass(frozen=True)
class LinearFunction:
    """
    Exact first-crossing distributions for a linear excursion-set barrier.

    Parameters
    ----------
    barrier : LinearBarrier, default=LinearBarrier()
        Barrier used to calculate the crossing distributions.
    cosmology : Cosmology, default=PLANCK2018
        Cosmological parameters used to compute and normalize the spectrum.
    """

    barrier: LinearBarrier = field(default_factory=LinearBarrier)
    cosmology: Cosmology = PLANCK2018

    def __call__(self, S: float, S0: float, delta0: float) -> float:
        """
        Evaluate the conditional first-crossing distribution.

        Parameters
        ----------
        S : float
            Final density variance.
        S0 : float
            Initial density variance.
        delta0 : float
            Initial overdensity.

        Returns
        -------
        float
            Conditional first-crossing distribution, or zero when ``S <= S0``.
        """

        if S <= S0:
            return 0.0

        ddelta = self.barrier(S0) - delta0


        gamma = self.barrier.derivative(S0)
        dS = S - S0

        return (
            ddelta / np.sqrt(2.0 * np.pi * dS**3)
            * np.exp(-(ddelta + gamma * dS)**2 / (2.0 * dS))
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
        Evaluate the conditional two-barrier first-crossing distribution.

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
        B_target = self.barrier(S1_z2)
        B_initial = delta1_z2

        if B_target <= B_initial:
            raise ValueError(
                "Invalid barrier ordering: the target barrier is not "
                "above the initial barrier at S1_z2."
            )
        
        return self.f(S2_z2, S1_z2, delta1_z2)

    def fcoll(
        self, S: float, S0: float, delta0: float
    ) -> float:
        """
        Evaluate the conditional collapsed fraction.

        Parameters
        ----------
        S : float
            Final density variance.
        S0 : float
            Initial density variance.
        delta0 : float
            Initial overdensity.

        Returns
        -------
        float
            Conditional collapsed fraction, or zero when ``S <= S0``.
        """

        if S <= S0:
            return 0.0

        ddelta = self.barrier(S0) - delta0

        gamma = self.barrier.derivative(S0)
        dS = S - S0

        term1 = erfc((ddelta + gamma * dS) / np.sqrt(2.0 * dS))
        term2 = np.exp(-2.0 * gamma * ddelta) * erfc(
            (ddelta - gamma * dS) / np.sqrt(2.0 * dS)
        )

        return 0.5 * (term1 + term2)
    
    def fcoll_double_barrier(
        self,
        S2: float,
        z2: float,
        S1: float,
        z1: float,
        cosmology: Cosmology | None = None,
    ) -> float:
        """
        Evaluate the conditional two-barrier collapsed fraction.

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
        B_target = self.barrier(S1_z2)
        B_initial = delta1_z2

        if B_target <= B_initial:
            raise ValueError(
                "Invalid barrier ordering: the target barrier is not "
                "above the initial barrier at S1_z2."
            )
        
        return self.fcoll(S2_z2, S1_z2, delta1_z2)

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

        if S <= 0:
            return 0.0

        alpha = self.barrier(0.0)
        gamma = self.barrier.derivative(0.0)

        return (
            alpha / np.sqrt(2.0 * np.pi * S**3)
            * np.exp(-(alpha + gamma * S)**2 / (2.0 * S))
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
            Unconditional collapsed fraction, or zero when ``S <= 0``.
        """

        if S <= 0:
            return 0.0

        alpha = self.barrier(0.0)
        gamma = self.barrier.derivative(0.0)

        term1 = erfc((alpha + gamma * S) / np.sqrt(2.0 * S))
        term2 = np.exp(-2.0 * gamma * alpha) * erfc(
            (alpha - gamma * S) / np.sqrt(2.0 * S)
        )

        return 0.5 * (term1 + term2)
