from dataclasses import dataclass, field

import numpy as np
from scipy.special import pbdv

from ..barriers.square_root import SquareRootBarrier
from ..constants.cosmology import PLANCK2018, Cosmology

# First 21 roots of D_lambda(-beta) = 0, for beta = 0.5.
_LIST_LAMBDA = (
    0.64883548647663399426950134333598847,
    2.45130587281936837791807329009418587,
    4.30210501230767110285640238445659,
    6.17758735814436106743165705571391,
    8.06857850741059762450665536857675,
    9.97044754413556749758056305572001,
    11.88048275829079658927288829976882,
    13.79693761293700093996806894705785,
    15.71861008655990571051209860517466,
    17.64463148295851541578860037419103,
    19.57434999796276314895993801528410,
    21.50726181319858077841662231882466,
    23.44296798555693537651873592794859,
    25.38114623918420065982438015146938,
    27.32153181422961627725389999361268,
    29.26390405563882749816448472017377,
    31.20807677088949610179623206025564,
    33.15389113837357015690970302350632,
    35.10121038764881584086071072962674,
    37.04991573898577849476777859364168,
    38.99990325610286038342432637412465,
)

# Values of (dD_lambda(-beta)/d beta) / I_lambda
# for beta = 0.5, evaluated at the corresponding eigenvalues.
_LIST_RATIO = (
    0.6893301989651177,
    -0.48149161900463844,
    0.15889725278439407,
    -0.03396711642952703,
    0.005344048168861163,
    -0.0006633476717894139,
    0.00006787241414434156,
    -5.899558772265094e-6,
    4.4533280252818574e-7,
    -2.968813403666907e-8,
    1.7711714433421124e-9,
    -9.55788467089404e-11,
    4.706709573265571e-12,
    -2.1307944406318005e-13,
    8.924199961692922e-15,
    -3.4766116834847715e-16,
    1.265762154241105e-17,
    -4.3247106192080895e-19,
    1.391759382803799e-20,
    -4.2324649639257643e-22,
    1.2198830867041322e-23,
)


@dataclass(frozen=True)
class SquareRootFunction:
    """
    First-crossing distributions for the square-root excursion-set barrier.

    Uses an eigenfunction expansion involving parabolic cylinder functions
    ``D_lambda(w)``. The expansion is implemented for ``beta = 0.5``.

    Parameters
    ----------
    barrier : SquareRootBarrier, default=SquareRootBarrier()
        Barrier used to calculate the crossing distributions.
    nmax : int, default=21
        Number of terms in the eigenfunction expansion. Must be between 1 and
        the number of tabulated eigenvalues.
    cosmology : Cosmology, default=PLANCK2018
        Cosmological parameters used to compute and normalize the spectrum.
    """

    barrier: SquareRootBarrier = field(default_factory=SquareRootBarrier)
    nmax: int = 21
    cosmology: Cosmology = PLANCK2018

    def __post_init__(self):
        """
        Validate the expansion order and supported barrier parameter.

        Raises
        ------
        ValueError
            If ``nmax`` is outside the available range or the barrier has
            ``beta`` different from 0.5.
        """
        if not 1 <= self.nmax <= len(_LIST_LAMBDA):
            raise ValueError(
                f"nmax must be between 1 and {len(_LIST_LAMBDA)}."
            )

        if not np.isclose(self.barrier.beta, 0.5, rtol=0.0, atol=1e-14):
            raise ValueError(
                "The SquareRoot first-crossing expansion is only "
                "implemented for beta = 0.5."
            )

    def _w(self, S0: float, delta0: float) -> float:
        """Return the dimensionless parabolic-cylinder argument."""

        if S0 <= 0:
            raise ValueError("S0 must be strictly positive.")

        return (
            np.sqrt(self.barrier.q) * self.barrier.delta_c - delta0
        ) / np.sqrt(S0)

    def __call__(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """
        Evaluate the conditional first-crossing distribution in the redshift-z convention.

        Parameters
        ----------
        S : float
            Final density variance at redshift z.
        S0 : float
            Initial density variance at redshift z; must be strictly positive.
        delta0 : float
            Initial overdensity at redshift z.

        Returns
        -------
        float
            Conditional first-crossing distribution, or zero when ``S <= S0``.

        Raises
        ------
        ValueError
            If ``S > S0`` and ``S0`` is not strictly positive.
        """

        if S <= S0:
            return 0.0

        w = self._w(S0, delta0)
        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            D_lambda = pbdv(lam, w)[0]

            value += (
                (S0 / S)**(lam / 2.0)
                * D_lambda
                * ratio
                / (2.0 * S)
            )

        return np.exp(
            (w**2 - self.barrier.beta**2) / 4.0
        ) * value
        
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
        B_target = self.barrier(S1_z2)
        B_initial = delta1_z2

        if B_target <= B_initial:
            raise ValueError(
                "Invalid barrier ordering: the target barrier is not "
                "above the initial barrier at S1_z2."
            )
        
        return self.f(S2_z2, S1_z2, delta1_z2)
    
    def fcoll(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """
        Evaluate the conditional collapsed fraction in the redshift-z convention.

        Parameters
        ----------
        S : float
            Final density variance at redshift z.
        S0 : float
            Initial density variance at redshift z; must be strictly positive.
        delta0 : float
            Initial overdensity at redshift z.

        Returns
        -------
        float
            Conditional collapsed fraction, or zero when ``S <= S0``.

        Raises
        ------
        ValueError
            If ``S > S0`` and ``S0`` is not strictly positive.
        """

        if S <= S0:
            return 0.0

        w = self._w(S0, delta0)
        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            D_lambda = pbdv(lam, w)[0]

            value += (
                D_lambda
                * ratio
                / lam
                * (S0 / S)**(lam / 2.0)
            )

        return 1.0 - np.exp(
            (w**2 - self.barrier.beta**2) / 4.0
        ) * value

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

        a = np.sqrt(self.barrier.q) * self.barrier.delta_c
        x = a / np.sqrt(S)

        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            value += ratio * x**lam

        return (
            np.exp(-self.barrier.beta**2 / 4.0)
            * value
            / (2.0 * S)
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

        a = np.sqrt(self.barrier.q) * self.barrier.delta_c
        x = a / np.sqrt(S)

        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            value += ratio / lam * x**lam

        return 1.0 - np.exp(
            -self.barrier.beta**2 / 4.0
        ) * value
        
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