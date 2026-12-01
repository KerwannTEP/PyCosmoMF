"""Halo accretion rates from the Volterra first-crossing solution."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad

from ..constants.cosmology import Cosmology
from ..constants.numerical import DELTA_C
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike
from ..utils.volterra_solver import solve_volterra_0


@dataclass
class VolterraHaloAccretionRate:
    """Compute halo accretion rates from Volterra first-crossing solutions.

    The supplied barrier is evaluated in the redshift-z convention, where its
    call returns ``B(S)`` and its ``derivative(S)`` method returns
    ``dB/dS``. Both methods are required by :func:`solve_volterra_0`;
    ``barrier_z(S, z, cosmology)`` supplies the present-day barrier height.

    The instantaneous rate uses Bayes' rule and the limit in which the
    conditional walk starts a small height ``g`` below the later barrier. Its
    conditional density is proportional to ``g``; ``gap_factors`` selects
    several finite gaps and Richardson extrapolation estimates the coefficient
    as ``g`` tends to zero. The Volterra solver uses a uniform variance grid,
    so results should be checked for convergence by increasing ``nbS`` and
    varying the gap factors.

    Parameters
    ----------
    barrier : callable
        Barrier object with ``barrier(S)``, ``barrier.derivative(S)``, and
        ``barrier.barrier_z(S, z, cosmology)``.
    power : power-spectrum provider, default=DEFAULT_POWER_SPECTRUM
        Provider of the cosmology, ``sigma(R)``, and ``dsigma_dR`` used by the
        mass-based rate methods.
    delta_c : float, default=DELTA_C
        Characteristic barrier height used to set a scale when a generic
        barrier has no ``delta_c`` attribute.
    nbS : int, default=100
        Number of variance grid points passed to ``solve_volterra_0`` for each
        unconditional or conditional first-crossing solve.
    gap_factors : tuple of float
        Strictly decreasing positive multipliers applied to
        ``sqrt(S2 - S1)`` to form the finite starting gaps. At least three are
        required for the two Richardson extrapolations.
    """

    barrier: Callable[[float], float]
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM
    delta_c: float = DELTA_C
    nbS: int = 200
    gap_factors: tuple[float, ...] = (
        0.4 / math.sqrt(0.5),
        0.2 / math.sqrt(0.5),
        0.1 / math.sqrt(0.5),
    )
    _unconditional_cache: dict[tuple[float, float], float] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self):
        """Validate the barrier interface and numerical solver settings.

        Raises
        ------
        TypeError
            If the barrier, its ``derivative``, or its ``barrier_z`` is not callable.
        ValueError
            If ``nbS`` is too small or ``gap_factors`` is not a decreasing
            sequence of at least three positive numbers.
        """
        if not callable(self.barrier) or not callable(getattr(self.barrier, "derivative", None)):
            raise TypeError("barrier must be callable and implement derivative(S).")
        if not callable(getattr(self.barrier, "barrier_z", None)):
            raise TypeError("barrier must implement barrier_z(S, z, cosmology).")
        if self.nbS < 2:
            raise ValueError("nbS must be at least 2.")
        if len(self.gap_factors) < 3 or any(gap <= 0.0 for gap in self.gap_factors):
            raise ValueError("gap_factors must contain at least three positive values.")
        if any(self.gap_factors[i] <= self.gap_factors[i + 1] for i in range(len(self.gap_factors) - 1)):
            raise ValueError("gap_factors must be in strictly decreasing order.")

    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology used by the supplied power-spectrum provider."""
        return self.power.cosmology

    @property
    def rho_m(self) -> float:
        """Mean comoving matter density, in solar masses per cubic Mpc."""
        return self.cosmology.rho_m_0

    def mass_to_radius(self, M: float) -> float:
        """Convert halo mass to its comoving top-hat radius.

        Parameters
        ----------
        M : float
            Halo mass in solar masses.

        Returns
        -------
        float
            Comoving radius in Mpc enclosing ``M`` at the mean matter density.
        """
        return (3.0 * M / (4.0 * math.pi * self.rho_m)) ** (1.0 / 3.0)

    def _variance_and_derivative(self, M: float, z: float = 0.0) -> tuple[float, float]:
        """Compute present-day variance and its mass derivative.

        The power-spectrum provider returns ``sigma(R, z)`` and
        ``d sigma / dR``. These are converted to ``S = sigma**2`` and
        ``dS/dM = 2 sigma (d sigma/dR) R/(3M)`` using the top-hat relation
        that mass is proportional to the cube of radius. The optional redshift
        is forwarded to the provider.

        Parameters
        ----------
        M : float
            Halo mass in solar masses.
        z : float, default=0.0
            Redshift at which to query the power-spectrum provider.

        Returns
        -------
        tuple[float, float]
            Variance ``S`` and derivative ``dS/dM``.
        """
        radius = self.mass_to_radius(M)
        sigma = self.power.sigma(radius, z)
        dsigma_dR = self.power.dsigma_dR(radius, z)
        return sigma**2, 2.0 * sigma * dsigma_dR * radius / (3.0 * M)

    def _unconditional(self, S: float, z: float) -> float:
        """Return the unconditional first-crossing density at ``(S, z)``.

        ``solve_volterra_0`` starts the walk at variance and overdensity zero,
        and returns the first-crossing density on a uniform grid ending at
        ``S``. The final density sample is cached by ``(S, z)`` because each
        rate evaluation reuses the unconditional factors.
        """
        key = (float(S), float(z))
        if key not in self._unconditional_cache:
            _, density, _ = solve_volterra_0(
                S,
                0.0,
                0.0,
                self.barrier,
                z=z,
                cosmology=self.cosmology,
                nbS=self.nbS,
            )
            self._unconditional_cache[key] = float(density[-1])
        return self._unconditional_cache[key]

    def _conditional_gap_coefficient(self, S1: float, S2: float, z: float) -> float:
        """Estimate the derivative of conditional density with respect to gap.

        The walk starts at ``S1`` just below the barrier, at height
        ``B_z(S1) - g``. For each gap ``g``, this method solves the conditional
        first-crossing problem to ``S2`` and forms ``q(g) = f(S2|S1,g)/g``.
        The gaps are geometrically spaced by a factor of two. The first
        Richardson step removes the leading term linear in ``g`` from ``q``;
        the second removes its leading quadratic term, yielding an estimate of
        ``K = lim(g -> 0) f(S2|S1,g)/g``.

        This is a finite-gap extrapolation, not a grid-convergence estimate.
        Its accuracy also depends on resolving the boundary layer with the
        ``nbS`` points used by ``solve_volterra_0``.

        Parameters
        ----------
        S1 : float
            Present-day variance of the starting halo.
        S2 : float
            Present-day variance of the final crossing, with ``S2 > S1``.
        z : float
            Redshift at which both barriers are evaluated.

        Returns
        -------
        float
            Extrapolated coefficient ``K``, with units of first-crossing
            density per unit barrier-height gap.
        """
        barrier_at_start = self.barrier.barrier_z(S1, z, self.cosmology)
        gap_scale = math.sqrt(S2 - S1)
        gaps = np.asarray(self.gap_factors, dtype=float) * gap_scale
        values = []

        for gap in gaps:
            _, density, _ = solve_volterra_0(
                S2,
                S1,
                barrier_at_start - float(gap),
                self.barrier,
                z=z,
                cosmology=self.cosmology,
                nbS=self.nbS,
            )
            values.append(float(density[-1]) / gap)

        first_extrapolation = 2.0 * np.asarray(values[1:]) - np.asarray(values[:-1])
        second_extrapolation = (
            4.0 * first_extrapolation[1:] - first_extrapolation[:-1]
        ) / 3.0
        return float(second_extrapolation[-1])

    def d2R_dz1dS1(self, S1: float, z1: float, S2: float, epsz: float = 1e-5) -> float:
        """Evaluate the instantaneous transition rate per ``dz dS1``.

        The rate is assembled from the small-gap coefficient and the ratio of
        unconditional first-crossing densities:

        ``|d B_z(S1)/dz| * K(S1,S2;z) * f(S1,z)/f(S2,z)``.

        The barrier derivative with redshift is a centered finite difference;
        the conditional coefficient and unconditional densities are computed
        with ``solve_volterra_0``. Variances are in the present-day convention.

        Parameters
        ----------
        S1 : float
            Present-day variance of the later-time halo.
        z1 : float
            Redshift at which the instantaneous rate is evaluated.
        S2 : float
            Present-day variance of the earlier-time halo; must be greater
            than ``S1`` for a nonzero transition rate.
        epsz : float, default=1e-5
            Redshift step for the centered numerical derivative of the barrier.

        Returns
        -------
        float
            Transition rate per unit redshift and unit ``S1``. Returns zero
            for nonpositive ``S1`` or when ``S2 <= S1``.
        """
        if S1 <= 0.0 or S2 <= S1:
            return 0.0

        dbarrier_dz = (
            self.barrier.barrier_z(S1, z1 + epsz, self.cosmology)
            - self.barrier.barrier_z(S1, z1 - epsz, self.cosmology)
        ) / (2.0 * epsz)
        gap_coefficient = self._conditional_gap_coefficient(S1, S2, z1)
        return (
            abs(dbarrier_dz)
            * gap_coefficient
            * self._unconditional(S1, z1)
            / self._unconditional(S2, z1)
        )

    def d2R_dlnadlndM(
        self, M1: float, z1: float, M2: float, epsz: float = 1e-5
    ) -> float:
        """Convert the variance-space rate to mass and scale-factor variables.

        Uses ``d ln(a)/dz = -1/(1+z)`` and
        ``dS1/d ln(Delta M) = (M1-M2)|dS1/dM1|`` to transform
        :meth:`d2R_dz1dS1` into a rate per ``d ln(a) d ln(Delta M)``.

        Parameters
        ----------
        M1 : float
            Later-time halo mass in solar masses.
        z1 : float
            Redshift of the later-time halo.
        M2 : float
            Earlier-time progenitor mass in solar masses; must not exceed
            ``M1``.
        epsz : float, default=1e-5
            Redshift step forwarded to :meth:`d2R_dz1dS1`.

        Returns
        -------
        float
            Transition rate per ``d ln(a) d ln(Delta M)``. Returns zero when
            ``M1 == M2``.

        Raises
        ------
        ValueError
            If ``M2 > M1``.
        """
        if M2 > M1:
            raise ValueError("M2 must be less than or equal to M1.")
        if M2 == M1:
            return 0.0

        S1, dS1dM1 = self._variance_and_derivative(M1)
        S2, _ = self._variance_and_derivative(M2)
        return (
            (M1 - M2)
            * abs(dS1dM1)
            * (1.0 + z1)
            * self.d2R_dz1dS1(S1, z1, S2, epsz)
        )

    def halo_mass_accretion_rate(
        self,
        z1: float,
        M2: float,
        x_min: float = 1e-3,
        x_max: float = 1e6,
        epsz: float = 1e-5,
        epsabs: float = 1e-5,
        epsrel: float = 1e-5,
        maxiter: int = 100,
    ) -> float:
        """Integrate progenitor transitions into a total fractional accretion rate.

        The integral is evaluated over ``x = Delta M/M2`` in logarithmic
        coordinates. Since ``M1 = M2(1+x)``, integrating
        ``d2R_dlnadlndM`` weighted by the accreted mass and dividing by ``M2``
        returns the fractional mass accretion rate per unit ``ln(a)``.

        Parameters
        ----------
        z1 : float
            Redshift at which to evaluate the rate.
        M2 : float
            Progenitor halo mass in solar masses.
        x_min, x_max : float
            Lower and upper integration limits for ``x = Delta M/M2``.
        epsz : float, default=1e-5
            Redshift step forwarded to the differential rate.
        epsabs, epsrel : float, default=1e-5
            Absolute and relative tolerances passed to ``scipy.integrate.quad``.
        maxiter : int, default=100
            Maximum number of iterations for the numerical integration.

        Returns
        -------
        float
            Total fractional mass accretion rate per unit ``ln(a)``.
        """
        result, _error = quad(
            lambda lnx: (M2 * np.exp(lnx))
            * self.d2R_dlnadlndM(M2 * (1.0 + np.exp(lnx)), z1, M2, epsz),
            np.log(x_min),
            np.log(x_max),
            epsabs=epsabs,
            epsrel=epsrel,
            limit=maxiter,
        )
        return result / M2


__all__ = ["VolterraHaloAccretionRate"]