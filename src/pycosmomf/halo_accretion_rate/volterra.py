"""Halo accretion rates from the Volterra first-crossing solution."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from ..barriers.linear import LinearBarrier
from ..constants.cosmology import Cosmology
from ..constants.numerical import DELTA_C
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike
from ..utils.volterra_solver import solve_volterra_0, solve_volterra_double_barrier_0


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
    gap_factors : tuple of float or None
        Strictly decreasing positive multipliers applied to
        ``sqrt(S2 - S1)`` to form finite starting gaps. If omitted, factors
        are chosen automatically. At least three are required.
    """

    barrier: Callable[[float], float]
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM
    delta_c: float = DELTA_C
    nbS: int = 200
    gap_factors: tuple[float, ...] | None = None
    _unconditional_cache: dict[tuple[float, float], float] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self):
        """Validate the barrier interface and numerical solver settings.

        Raises
        ------
        TypeError
            If the barrier, its ``derivative``, its ``barrier_z``, or its ``derivative_z_barrier_z`` is not callable.
        ValueError
            If ``nbS`` is too small or ``gap_factors`` is not a decreasing
            sequence of at least three positive numbers.
        """
        if not callable(self.barrier) or not callable(getattr(self.barrier, "derivative", None)):
            raise TypeError("barrier must be callable and implement derivative(S).")
        if not callable(getattr(self.barrier, "barrier_z", None)):
            raise TypeError("barrier must implement barrier_z(S, z, cosmology).")
        if not callable(getattr(self.barrier, "derivative_z_barrier_z", None)):
            raise TypeError("barrier must implement derivative_z_barrier_z(S, z, cosmology).")
        if self.nbS < 2:
            raise ValueError("nbS must be at least 2.")
        if self.gap_factors is None:
            # The unresolved boundary layer scales as gap**2, while grid spacing
            # scales as 1/nbS. Preserve the nbS=200 gaps on coarser grids and
            # shrink them as sqrt(200 / nbS) when refining.
            refinement = math.sqrt(min(1.0, 200.0 / self.nbS))
            self.gap_factors = tuple(
                factor * refinement
                for factor in (
                    0.4 / math.sqrt(0.5),
                    0.2 / math.sqrt(0.5),
                    0.1 / math.sqrt(0.5),
                )
            )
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

        Each requested present-day barrier gap is represented by a forward
        redshift step. :func:`solve_volterra_double_barrier_0` then computes
        the conditional density in the present-day convention, and this method
        extrapolates ``f(S2,z2|S1,z)/g`` to zero actual barrier gap.

        This finite-gap extrapolation is not a grid-convergence estimate. Its
        accuracy depends on resolving the initial crossing layer with ``nbS``.

        Parameters
        ----------
        S1 : float
            Present-day variance of the starting halo.
        S2 : float
            Present-day variance of the final crossing, with ``S2 > S1``.
        z : float
            Redshift of the initial barrier crossing.

        Returns
        -------
        float
            Extrapolated coefficient ``K``, with units of present-day
            first-crossing density per unit present-day barrier-height gap.
        """
        barrier_at_start = self.barrier.barrier_z(S1, z, self.cosmology)
        barrier_slope = self.barrier.derivative_z_barrier_z(
            S1, z, self.cosmology
        )
        if not math.isfinite(barrier_slope) or barrier_slope <= 0.0:
            return 0.0

        gap_scale = math.sqrt(S2 - S1)
        target_gaps = np.asarray(self.gap_factors, dtype=float) * gap_scale
        actual_gaps = []
        values = []

        for target_gap in target_gaps:
            target_gap = float(target_gap)

            def gap_residual(redshift: float) -> float:
                return (
                    self.barrier.barrier_z(S1, redshift, self.cosmology)
                    - barrier_at_start
                    - target_gap
                )

            z_lower = z
            z_upper = z + target_gap / barrier_slope
            while gap_residual(z_upper) < 0.0:
                z_upper = z + 2.0 * (z_upper - z)
            z2 = brentq(gap_residual, z_lower, z_upper)
            actual_gap = gap_residual(z2) + target_gap
            _, density, _ = solve_volterra_double_barrier_0(
                S2=S2,
                z2=z2,
                S1=S1,
                z1=z,
                barrier=self.barrier,
                cosmology=self.cosmology,
                nbS=self.nbS,
            )
            actual_gaps.append(actual_gap)
            values.append(float(density[-1]) / actual_gap)

        return float(np.polynomial.polynomial.polyfit(actual_gaps, values, 2)[0])

    def d2R_dz1dS1(self, S1: float, z1: float, S2: float, epsz: float = 1e-5) -> float:
        """Evaluate the instantaneous transition rate per ``dz dS1``.

        For a linear barrier, the conditional density divided by the forward
        redshift step is extrapolated directly to zero step. Curved barriers
        use the finite barrier-gap coefficient and the unconditional ratio:

        ``d B_z(S1)/dz * K(S1,S2;z) * f(S1,z)/f(S2,z)``.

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
            Base forward redshift step used for the linear-barrier extrapolation.

        Returns
        -------
        float
            Transition rate per unit redshift and unit ``S1``. Returns zero
            for nonpositive ``S1``, when ``S2 <= S1``, or when the
            earlier-redshift barrier is at or below the starting point.
        """
        if S1 <= 0.0 or S2 <= S1:
            return 0.0

        if isinstance(self.barrier, LinearBarrier):
            if not math.isfinite(epsz) or epsz <= 0.0:
                raise ValueError("epsz must be finite and positive.")
            barrier_slope = self.barrier.derivative_z_barrier_z(
                S1, z1, self.cosmology
            )
            if barrier_slope <= 0.0:
                return 0.0
            steps = epsz * np.array((1.0, 2.0, 4.0))
            values = []
            for step in steps:
                _, density, _ = solve_volterra_double_barrier_0(
                    S2=S2,
                    z2=z1 + float(step),
                    S1=S1,
                    z1=z1,
                    barrier=self.barrier,
                    cosmology=self.cosmology,
                    nbS=self.nbS,
                )
                values.append(float(density[-1]) / step)
            derivative = float(
                np.polynomial.polynomial.polyfit(steps / steps[-1], values, 2)[0]
            )
            return derivative * self._unconditional(S1, z1) / self._unconditional(S2, z1)

        dbarrier_dz = self.barrier.derivative_z_barrier_z(S1, z1, self.cosmology)
        gap_coefficient = self._conditional_gap_coefficient(S1, S2, z1)
        return (
            dbarrier_dz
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