from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import trapezoid

from ..constants.cosmology import Cosmology, YOSHIDA2003


@dataclass(frozen=True)
class EH98PowerSpectrum:
    """
    Linear power spectrum using the Eisenstein & Hu (1998) no-wiggle transfer function.

    The spectrum is ``P(k) = A * k**n_eff(k) * T(k)**2``, where
    ``n_eff(k) = n_s + 0.5 * dn_dlnk * ln(k / k0)``. Its amplitude is
    normalized so that ``sigma(8 / h Mpc) = sigma8``. Cosmological parameters
    are taken from ``cosmology``.

    The default cosmology is the Lambda-CDM model of Yoshida et al. (2003).

    Parameters
    ----------
    cosmology : Cosmology, default=YOSHIDA2003
        Cosmological parameters used to compute and normalize the spectrum.
    dn_dlnk : float, default=0.0
        Running of the spectral index with logarithmic wavenumber.
    k0 : float, default=0.05
        Pivot wavenumber for the running, in inverse Mpc.
    lnk_min : float, default=log(1e-5)
        Natural logarithm of the minimum wavenumber in the integration grid.
    lnk_max : float, default=log(1e5)
        Natural logarithm of the maximum wavenumber in the integration grid.
    n_k : int, default=40000
        Number of samples in the logarithmic wavenumber integration grid.

    Notes
    -----
    Wavenumber ``k`` is in inverse comoving Mpc, and radius ``R`` is in
    comoving Mpc (not Mpc/h). ``sigma(R)`` is linearly extrapolated to
    redshift zero.
    """

    cosmology: Cosmology = YOSHIDA2003
    dn_dlnk: float = 0.0
    k0: float = 0.05           # pivot of the running, in Mpc^-1
    lnk_min: float = float(np.log(1e-5))
    lnk_max: float = float(np.log(1e5))
    n_k: int = 40000

    @property
    def omega_m(self) -> float:
        """Return the matter density parameter of the cosmology."""
        return self.cosmology.omega_m

    @property
    def omega_b(self) -> float:
        """Return the baryon density parameter of the cosmology."""
        return self.cosmology.omega_b

    @property
    def h(self) -> float:
        """Return the dimensionless Hubble parameter of the cosmology."""
        return self.cosmology.h

    @property
    def n_s(self) -> float:
        """Return the scalar spectral index of the cosmology."""
        return self.cosmology.n_s

    @property
    def sigma8(self) -> float:
        """Return the cosmology's RMS fluctuation on 8 ``h**-1`` Mpc scales."""
        return self.cosmology.sigma8

    @property
    def t_cmb(self) -> float:
        """Return the CMB temperature of the cosmology in kelvin."""
        return self.cosmology.t_cmb

    # ------------------------------ spectrum ---------------------------------
    def transfer(self, k):
        """
        Evaluate the Eisenstein-Hu no-wiggle transfer function ``T(k)``.

        Parameters
        ----------
        k : float or array-like
            Wavenumber in inverse comoving Mpc.

        Returns
        -------
        float or numpy.ndarray
            Transfer function at ``k``.
        """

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
        """Evaluate the spherical top-hat window, using a series near zero."""

        x = np.asarray(x, dtype=float)
        small = x < 1e-2
        xs = np.where(small, 1.0, x)

        w = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / xs**3

        return np.where(small, 1.0 - x**2 / 10.0 + x**4 / 280.0, w)

    @staticmethod
    def _dwindow(x):
        """Evaluate the derivative of the spherical top-hat window."""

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
        """
        Evaluate the normalized linear power spectrum at redshift zero.

        Parameters
        ----------
        k : float or array-like
            Wavenumber in inverse comoving Mpc.

        Returns
        -------
        float or numpy.ndarray
            Power spectrum in cubic Mpc.
        """

        return self._norm * self._unnormalized_power(k)

    def sigma(self, R: float) -> float:
        """
        Evaluate the RMS density fluctuation ``sigma(R)``.

        Parameters
        ----------
        R : float
            Comoving smoothing radius in Mpc. Must be strictly positive.

        Returns
        -------
        float
            RMS density fluctuation at ``R``, extrapolated to redshift zero.

        Raises
        ------
        ValueError
            If ``R`` is not strictly positive.
        """

        if R <= 0.0:
            raise ValueError("R must be positive.")

        return float(np.sqrt(self._norm * self._sigma2_unnormalized(R)))

    def dsigma_dR(self, R: float) -> float:
        """
        Evaluate the radius derivative of the RMS density fluctuation.

        Parameters
        ----------
        R : float
            Comoving smoothing radius in Mpc. Must be strictly positive.

        Returns
        -------
        float
            Derivative ``d sigma / dR`` in inverse Mpc.

        Raises
        ------
        ValueError
            If ``R`` is not strictly positive.
        """

        if R <= 0.0:
            raise ValueError("R must be positive.")

        sigma = self.sigma(R)

        return self._norm * self._dsigma2_dR_unnormalized(R) / (2.0 * sigma)

    def growth_factor(self, z):
        """
        Evaluate the linear growth factor normalized to ``D(0) = 1``.

        Parameters
        ----------
        z : float or array-like
            Redshift at which to evaluate the growth factor.

        Returns
        -------
        float or numpy.ndarray
            Linear growth factor at ``z``.
        """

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