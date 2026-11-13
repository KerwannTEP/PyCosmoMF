"""Planck 2018 CAMB-calibrated fit for density fluctuations."""

from math import exp, isfinite, log

from ..constants.cosmology import PLANCK2018, Cosmology


class Planck2018CAMBSigmaFit:
    """Analytic fit to Planck 2018 CAMB values of ``sigma(R)``.

    The fit is valid for comoving radii from 0.2 ckpc to 10 cGpc, expressed
    in comoving Mpc. It is calibrated to the redshift-zero RMS density
    fluctuation and its analytic radius derivative, which are scaled to other
    redshifts using the Planck 2018 linear growth factor.
    """

    min_radius = 2e-4
    max_radius = 1e4

    @property
    def cosmology(self) -> Cosmology:
        """Return the Planck 2018 cosmology used to calibrate this fit."""
        return PLANCK2018

    def _evaluate(self, R: float) -> tuple[float, float]:
        if not isfinite(R) or not self.min_radius <= R <= self.max_radius:
            raise ValueError(
                f"R must be finite and in [{self.min_radius}, {self.max_radius}] Mpc."
            )

        log_radius = log(R)

        a = exp(log(1.1836934) * log_radius)
        da_dlog_radius = a * log(1.1836934)

        b_power = exp(log(1.0762854) * (log_radius + 3.9579794))
        b_power_log_radius = exp(log(b_power) * log_radius)
        b = 0.03489333 * b_power_log_radius + 0.02551197
        db_dlog_radius = (
            0.03489333
            * b_power_log_radius
            * log(1.0762854)
            * (2.0 * log_radius + 3.9579794)
        )

        c_power = exp(log(1.1163416) * (log_radius + 2.8226418))
        c = -0.027522203 * exp(c_power)
        dc_dlog_radius = c * c_power * log(1.1163416)

        b_to_c = exp(c * log(b))
        db_to_c_dlog_radius = b_to_c * (
            dc_dlog_radius * log(b) + c * db_dlog_radius / b
        )

        exponent = 1.260265 * (-2.0 * a + b_to_c + 1.4800285)
        sigma = exp(exponent)
        dsigma_dR = (
            sigma
            * 1.260265
            * (-2.0 * da_dlog_radius + db_to_c_dlog_radius)
            / R
        )
        return sigma, dsigma_dR

    def sigma(self, R: float, z: float = 0.0) -> float:
        """Evaluate ``sigma(R, z)`` for a comoving radius ``R`` in Mpc."""
        return self._evaluate(R)[0] * self.cosmology.growth_factor(z)

    def dsigma_dR(self, R: float, z: float = 0.0) -> float:
        """Evaluate ``d sigma(R, z) / dR`` in inverse Mpc."""
        return self._evaluate(R)[1] * self.cosmology.growth_factor(z)


PLANCK2018_CAMB_SIGMA_FIT = Planck2018CAMBSigmaFit()
