from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import trapezoid

from ..constants.cosmology import Cosmology, YOSHIDA2003


@dataclass(frozen=True)
class EH98PowerSpectrum:
    """
    Linear power spectrum P(k) = A k^{n_eff(k)} T^2(k) with the
    Eisenstein & Hu (1998) no-wiggle transfer function (their Eqs. 26, 28-31).

    The amplitude A is fixed by sigma(8/h Mpc) = sigma8, with n_s, sigma8,
    Omega_m, Omega_b, h and T_CMB taken from `cosmology`.
    n_eff(k) = n_s + 0.5 * dn_dlnk * ln(k / k0); the default has no running,
    so P(k) ~ k T^2(k).

    The default cosmology is the Lambda-CDM model of Yoshida et al. (2003).

    Units: k in comoving Mpc^-1, R in comoving Mpc (not Mpc/h), sigma(R)
    linearly extrapolated to z = 0, as for `sigma_density`.
    """

    cosmology: Cosmology = YOSHIDA2003
    dn_dlnk: float = 0.0
    k0: float = 0.05           # pivot of the running, in Mpc^-1
    lnk_min: float = float(np.log(1e-5))
    lnk_max: float = float(np.log(1e5))
    n_k: int = 40000

    @property
    def omega_m(self) -> float:
        return self.cosmology.omega_m

    @property
    def omega_b(self) -> float:
        return self.cosmology.omega_b

    @property
    def h(self) -> float:
        return self.cosmology.h

    @property
    def n_s(self) -> float:
        return self.cosmology.n_s

    @property
    def sigma8(self) -> float:
        return self.cosmology.sigma8

    @property
    def t_cmb(self) -> float:
        return self.cosmology.t_cmb

    # ------------------------------ spectrum ---------------------------------
    def transfer(self, k):
        """EH98 no-wiggle transfer function T(k); k in Mpc^-1."""

        k = np.asarray(k, dtype=float)

        om_h2 = self.omega_m * self.h**2
        ob_h2 = self.omega_b * self.h**2
        fb = self.omega_b / self.omega_m
        theta = self.t_cmb / 2.7

        # sound horizon (fitting formula) in Mpc
        s = 44.5 * np.log(9.83 / om_h2) / np.sqrt(1.0 + 10.0 * ob_h2**0.75)

        alpha = (
            1.0
            - 0.328 * np.log(431.0 * om_h2) * fb
            + 0.38 * np.log(22.3 * om_h2) * fb**2
        )

        gamma_eff = self.omega_m * self.h * (
            alpha + (1.0 - alpha) / (1.0 + (0.43 * k * s)**4)
        )

        q = (k / self.h) * theta**2 / gamma_eff

        L0 = np.log(2.0 * np.e + 1.8 * q)
        C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)

        return L0 / (L0 + C0 * q**2)

    def _unnormalized_power(self, k):
        k = np.asarray(k, dtype=float)
        n_eff = self.n_s + 0.5 * self.dn_dlnk * np.log(k / self.k0)
        return k**n_eff * self.transfer(k)**2

    @cached_property
    def _grid(self):
        lnk = np.linspace(self.lnk_min, self.lnk_max, self.n_k)
        k = np.exp(lnk)
        return lnk, k, self._unnormalized_power(k)

    # --------------------------- top-hat window ------------------------------
    @staticmethod
    def _window(x):
        """W(x) = 3 (sin x - x cos x) / x^3, with a series for small x."""

        x = np.asarray(x, dtype=float)
        small = x < 1e-2
        xs = np.where(small, 1.0, x)

        w = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / xs**3

        return np.where(small, 1.0 - x**2 / 10.0 + x**4 / 280.0, w)

    @staticmethod
    def _dwindow(x):
        """dW/dx, with a series for small x."""

        x = np.asarray(x, dtype=float)
        small = x < 5e-2
        xs = np.where(small, 1.0, x)

        dw = 3.0 * (
            xs**2 * np.sin(xs) - 3.0 * np.sin(xs) + 3.0 * xs * np.cos(xs)
        ) / xs**4

        return np.where(
            small,
            -x / 5.0 + x**3 / 70.0 - x**5 / 2520.0,
            dw,
        )

    # ------------------------------ variance ---------------------------------
    def _sigma2_unnormalized(self, R: float) -> float:
        lnk, k, pk = self._grid
        w = self._window(k * R)
        return float(trapezoid(pk * w**2 * k**3 / (2.0 * np.pi**2), lnk))

    def _dsigma2_dR_unnormalized(self, R: float) -> float:
        lnk, k, pk = self._grid
        x = k * R
        w = self._window(x)
        dw = self._dwindow(x)
        # d(W^2)/dR = 2 W k W'(x)
        return float(
            trapezoid(
                pk * 2.0 * w * k * dw * k**3 / (2.0 * np.pi**2),
                lnk,
            )
        )

    @cached_property
    def _norm(self) -> float:
        return self.sigma8**2 / self._sigma2_unnormalized(8.0 / self.h)

    # ------------------------------- public API ------------------------------
    def power_spectrum(self, k):
        """Normalized linear power spectrum P(k) at z = 0, in Mpc^3."""

        return self._norm * self._unnormalized_power(k)

    def sigma(self, R: float) -> float:
        """RMS density fluctuation sigma(R); R in comoving Mpc."""

        if R <= 0.0:
            raise ValueError("R must be positive.")

        return float(np.sqrt(self._norm * self._sigma2_unnormalized(R)))

    def dsigma_dR(self, R: float) -> float:
        """d sigma / dR in comoving Mpc^-1."""

        if R <= 0.0:
            raise ValueError("R must be positive.")

        sigma = self.sigma(R)

        return self._norm * self._dsigma2_dR_unnormalized(R) / (2.0 * sigma)

    def growth_factor(self, z):
        """Linear growth factor D(z)/D(0) for this cosmology."""

        return self.cosmology.growth_factor(z)



# # Yoshida et al. (2003) models
# YOSHIDA_LCDM = EH98PowerSpectrum()
# YOSHIDA_RSI = EH98PowerSpectrum(n_s=0.93, dn_dlnk=-0.03, k0=0.05)


# def sigma_density_eh98(R: float) -> float:
#     """sigma(R) for the Yoshida et al. LCDM model (EH98 no-wiggle, n_s = 1)."""

#     return YOSHIDA_LCDM.sigma(R)


# def dsigma_density_eh98_dR(R: float) -> float:
#     """d sigma / dR for the Yoshida et al. LCDM model, in comoving Mpc^-1."""

#     return YOSHIDA_LCDM.dsigma_dR(R)