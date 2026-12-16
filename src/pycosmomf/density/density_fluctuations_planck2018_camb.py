"""Planck 2018 CAMB-calibrated fit for density fluctuations."""

from math import exp, isfinite, log

from ..constants.cosmology import PLANCK2018, Cosmology


class Planck2018CAMBSigmaFit:
    """Analytic fit to Planck 2018 CAMB values of ``sigma(R)``.

    The fit is valid for comoving radii from 1 ckpc to 10 cGpc, expressed
    in comoving Mpc. It is calibrated to the redshift-zero RMS density
    fluctuation and its analytic radius derivative, which are scaled to other
    redshifts using the Planck 2018 linear growth factor.
    """

    min_radius = 1e-3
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

        log_R = log(R)

        # Compute B(R) = 0.02551197 + 0.03489333 * R^(0.073516*ln(R) + 0.29098)
        exponent_B = 0.073516 * log_R + 0.29098
        R_power_B = R ** exponent_B
        B = 0.02551197 + 0.03489333 * R_power_B
        # d/d(ln R) of R^(0.073516*ln(R) + 0.29098) = R^(...) * (0.147032*ln(R) + 0.29098)
        dB_dlog_R = 0.03489333 * R_power_B * (0.147032 * log_R + 0.29098)

        # Compute E(R) = 0.027522203 * exp(1.3643 * R^0.110057)
        power_E = 0.110057
        R_power_E = R ** power_E
        E = 0.027522203 * exp(1.3643 * R_power_E)
        # d/d(ln R) of exp(1.3643 * R^0.110057) = exp(...) * 1.3643 * 0.110057 * R^0.110057
        dE_dlog_R = E * 1.3643 * power_E * R_power_E

        # Compute B(R)^(-E(R))
        B_to_minus_E = B ** (-E)
        dB_to_minus_E_dlog_R = B_to_minus_E * (
            -dE_dlog_R * log(B) - E * dB_dlog_R / B
        )

        # Main exponent: 1.86523 - 2.52053*R^0.16864 + 1.260265*B(R)^(-E(R))
        power_main = 0.16864
        R_power_main = R ** power_main
        dR_power_main_dlog_R = power_main * R_power_main

        exponent = 1.86523 - 2.52053 * R_power_main + 1.260265 * B_to_minus_E
        sigma = exp(exponent)
        dsigma_dR = (
            sigma
            * (-2.52053 * dR_power_main_dlog_R + 1.260265 * dB_to_minus_E_dlog_R)
            / R
        )
        return sigma, dsigma_dR

    def sigma(self, R: float, z: float = 0.0) -> float:
        """
        Evaluate the RMS density fluctuation ``sigma(R, z)`` fitted for Planck2018 TT,TE,EE+lowE+lensing.
    
        Parameters
        ----------
        R : float
            Comoving smoothing radius in Mpc. Must be strictly positive.
        z : float, default=0.0
            Redshift at which to evaluate the linearly extrapolated fluctuation.
    
        Returns
        -------
        float
            RMS density fluctuation at ``R`` and ``z``.
    
        Raises
        ------
        ValueError
            If ``R`` is not in the valid range of precomputed radii.
        """
        return self._evaluate(R)[0] * self.cosmology.growth_factor(z)

    def dsigma_dR(self, R: float, z: float = 0.0) -> float:
        """
        Evaluate ``d sigma(R, z) / dR`` fitted for Planck2018 TT,TE,EE+lowE+lensing.
    
        Parameters
        ----------
        R : float
            Comoving smoothing radius in Mpc. Must be strictly positive.
        z : float, default=0.0
            Redshift at which to evaluate the linearly extrapolated derivative.
    
        Returns
        -------
        float
            Derivative ``d sigma / dR`` in inverse Mpc.
    
        Raises
        ------
        ValueError
            If ``R`` is not strictly positive.
        """
        return self._evaluate(R)[1] * self.cosmology.growth_factor(z)


PLANCK2018_CAMB_SIGMA_FIT = Planck2018CAMBSigmaFit()
