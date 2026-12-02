"""Analytic halo accretion rates for the square-root excursion-set barrier."""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad

from ..constants.cosmology import Cosmology
from ..constants.numerical import DELTA_C
from ..crossing_laws.square_root import SquareRootFunction
from ..density import DEFAULT_POWER_SPECTRUM, _PowerSpectrumLike


@dataclass(frozen=True)
class SquareRootHaloAccretionRate:
    """Square-root-barrier accretion rates from the eigenfunction solution.

    Parameters
    ----------
    q : float, default=0.55
        Parameter controlling the constant barrier contribution.
    beta : float, default=0.5
        Amplitude of the square-root term. The eigenfunction solution requires
        ``beta=0.5``.
    delta_c : float, default=DELTA_C
        Critical overdensity.
    nmax : int, default=21
        Number of terms in the crossing-law eigenfunction expansion.
    power : power-spectrum provider, default=DEFAULT_POWER_SPECTRUM
        Provides the cosmology and mass-variance relation.
    """

    q: float = 0.55
    beta: float = 0.5
    delta_c: float = DELTA_C
    nmax: int = 21
    power: _PowerSpectrumLike = DEFAULT_POWER_SPECTRUM
    crossing: SquareRootFunction = field(init=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "crossing",
            SquareRootFunction(
                q=self.q,
                beta=self.beta,
                nmax=self.nmax,
                cosmology=self.power.cosmology,
                delta_c=self.delta_c,
            ),
        )

    @property
    def cosmology(self) -> Cosmology:
        """Cosmology associated with the power-spectrum provider."""
        return self.power.cosmology

    @property
    def rho_m(self) -> float:
        """Mean comoving matter density in solar masses per cubic Mpc."""
        return self.cosmology.rho_m_0

    def mass_to_radius(self, M: float) -> float:
        """Convert mass in solar masses to comoving top-hat radius in Mpc."""
        return (3.0 * M / (4.0 * math.pi * self.rho_m)) ** (1.0 / 3.0)

    def _variance_and_derivative(self, M: float) -> tuple[float, float]:
        """Return present-day variance and its mass derivative."""
        radius = self.mass_to_radius(M)
        sigma = self.power.sigma(radius)
        dsigma_dR = self.power.dsigma_dR(radius)
        return sigma**2, 2.0 * sigma * dsigma_dR * radius / (3.0 * M)

    def _conditional_gap_coefficient(self, S1: float, S2: float, z: float) -> float:
        """Return the present-day conditional density derivative at zero gap."""
        variance_gap = S2 - S1
        ratio = S1 / S2
        slope = self.beta / (2.0 * math.sqrt(S1))
        tangent_value = math.exp(-0.5 * slope**2 * variance_gap) / math.sqrt(
            2.0 * math.pi * variance_gap**3
        )
        if ratio >= 0.85:
            return tangent_value

        growth = self.cosmology.growth_factor(z)
        series_value = growth**3 * self.crossing.f_gap_derivative(
            S2 * growth**2, S1 * growth**2
        )
        if ratio <= 0.70:
            return series_value

        blend = (ratio - 0.70) / 0.15
        blend = blend**2 * (3.0 - 2.0 * blend)
        return (1.0 - blend) * series_value + blend * tangent_value

    def _log_unconditional(self, S: float, z: float) -> float:
        """Return a stable log unconditional density in the present-day convention."""
        growth = self.cosmology.growth_factor(z)
        barrier_height = math.sqrt(self.q) * self.delta_c / growth
        root_variance = math.sqrt(S)
        scaled_height = barrier_height / root_variance

        if scaled_height <= 2.8:
            density = float(self.crossing.f_unconditional_0(S, z))
            if math.isfinite(density) and density > 0.0:
                return math.log(density)

        return (
            math.log(barrier_height + 0.5 * self.beta * root_variance)
            - 0.5 * math.log(2.0 * math.pi)
            - 1.5 * math.log(S)
            - 0.5 * (scaled_height + self.beta) ** 2
        )

    def d2R_dz1dS1(
        self, S1: float, z1: float, S2: float, epsz: float = 1e-5
    ) -> float:
        """Return the analytic instantaneous rate per ``dz dS1``.

        ``epsz`` is accepted for API compatibility; this analytic rate does not
        use a finite redshift difference.
        """
        if S1 <= 0.0 or S2 <= S1:
            return 0.0

        barrier = self.crossing.barrier
        derivative = barrier.derivative_z_barrier_z(S1, z1, self.cosmology)
        if derivative <= 0.0:
            return 0.0

        conditional = self._conditional_gap_coefficient(S1, S2, z1)
        log_unconditional_ratio = self._log_unconditional(S1, z1) - self._log_unconditional(
            S2, z1
        )
        return derivative * conditional * math.exp(log_unconditional_ratio)

    def d2R_dlnadlndM(
        self, M1: float, z1: float, M2: float, epsz: float = 1e-5
    ) -> float:
        """Return the rate per ``d ln(a) d ln(Delta M)``."""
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
        """Integrate the accreted mass into a fractional rate per unit ``ln(a)``."""
        if x_min <= 0.0 or x_max <= x_min:
            raise ValueError("Integration limits must satisfy 0 < x_min < x_max.")
        result, _error = quad(
            lambda log_x: (M2 * np.exp(log_x))
            * self.d2R_dlnadlndM(
                M2 * (1.0 + np.exp(log_x)), z1, M2, epsz
            ),
            np.log(x_min),
            np.log(x_max),
            epsabs=epsabs,
            epsrel=epsrel,
            limit=maxiter,
        )
        return result / M2


__all__ = ["SquareRootHaloAccretionRate"]
