"""Linear-barrier halo mass functions."""

from dataclasses import dataclass

from ..constants.cosmology import RHO_CRIT_0, OMEGA_M
from ..crossing_laws.barkana_loeb import BarkanaFunction
from ..density.density_fluctuations import (
    sigma_density,
    dsigma_density_dR,
)
from ..utils import M_to_R


RHO_M = RHO_CRIT_0 * OMEGA_M


@dataclass(frozen=True)
class BarkanaHaloMassFunction:
    """Conditional Barkana-Loeb halo mass functions."""

    crossing: BarkanaFunction = BarkanaFunction()

    @staticmethod
    def _variance_and_derivative(M: float) -> tuple[float, float]:
        """Return S(M) and dS/dM."""

        R = M_to_R(M)

        sigma = sigma_density(R)
        dsigma_dR = dsigma_density_dR(R)

        S = sigma**2
        dS_dM = 2.0 * sigma * dsigma_dR * R / (3.0 * M)

        return S, dS_dM

    def dndM_conditional(
        self,
        M: float,
        M0: float,
        delta0: float,
    ) -> float:
        """Conditional halo mass function dn/dM."""

        S, dS_dM = self._variance_and_derivative(M)
        S0, _ = self._variance_and_derivative(M0)

        f = self.crossing.f(S, S0, delta0)

        return RHO_M / M * f * abs(dS_dM)