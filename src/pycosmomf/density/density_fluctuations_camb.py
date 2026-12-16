"""Linear power spectrum and density fluctuations computed with CAMB."""

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import trapezoid

from ..constants.cosmology import PLANCK2018, Cosmology


@dataclass(frozen=True)
class CAMBPowerSpectrum:
    """Linear CAMB power spectrum and its top-hat ``sigma(R)`` relation.

    CAMB is used to calculate the redshift-zero linear matter power spectrum.
    Its amplitude is rescaled to match ``cosmology.sigma8``. CAMB's tabulated
    spectrum is precomputed during initialization and converted to units of
    inverse Mpc and cubic Mpc.

    Parameters
    ----------
    cosmology : Cosmology, default=PLANCK2018
        Cosmological parameters used to compute the spectrum.
    k_min : float, default=1e-4
        Minimum wavenumber in inverse comoving Mpc.
    k_max : float, default=1e3
        Maximum wavenumber in inverse comoving Mpc.
    n_k : int, default=4096
        Number of logarithmically spaced wavenumbers in the tabulated spectrum.

    Notes
    -----
    Wavenumber ``k`` is in inverse comoving Mpc, and radius ``R`` is in
    comoving Mpc (not Mpc/h). ``sigma(R)`` is linearly extrapolated to
    redshift zero. The public ``sigma`` methods can scale these quantities to
    another redshift using the cosmological linear growth factor. Install the
    optional ``camb`` dependency to use this class.
    """

    cosmology: Cosmology = PLANCK2018
    k_min: float = 1e-4
    k_max: float = 1e3
    n_k: int = 4096
    _k: np.ndarray = field(init=False, repr=False, compare=False)
    _lnk: np.ndarray = field(init=False, repr=False, compare=False)
    _pk: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.k_min)
            or not np.isfinite(self.k_max)
            or self.k_min <= 0.0
            or self.k_max <= self.k_min
        ):
            raise ValueError("k_min and k_max must be finite, positive, and increasing.")
        if not isinstance(self.n_k, int) or self.n_k < 3:
            raise ValueError("n_k must be an integer of at least 3.")

        try:
            import camb
        except ImportError as exc:
            raise ImportError(
                "CAMBPowerSpectrum requires the optional CAMB dependency; "
                "install it with `pip install PyCosmoMF[camb]`."
            ) from exc

        params = camb.CAMBparams()
        params.set_cosmology(
            H0=100.0 * self.h,
            ombh2=self.cosmology.omega_b_h2,
            omch2=self.cosmology.omega_c_h2,
            omk=self.cosmology.omega_k,
            TCMB=self.t_cmb,
            mnu=0.0,
            num_massive_neutrinos=0,
        )
        params.InitPower.set_params(As=2e-9, ns=self.n_s)
        params.set_matter_power(
            redshifts=[0.0],
            kmax=self.k_max,
            nonlinear=False,
        )

        results = camb.get_results(params)
        kh, _, pk_h_units = results.get_matter_power_spectrum(
            minkh=self.k_min / self.h,
            maxkh=self.k_max / self.h,
            npoints=self.n_k,
        )
        sigma8_camb = float(results.get_sigma8_0())
        if not np.isfinite(sigma8_camb) or sigma8_camb <= 0.0:
            raise ValueError("CAMB returned an invalid sigma8 value.")

        k = np.asarray(kh, dtype=float) * self.h
        pk = np.asarray(pk_h_units[0], dtype=float) / self.h**3
        pk *= (self.sigma8 / sigma8_camb) ** 2
        k[0] = self.k_min
        k[-1] = self.k_max
        if not np.all(np.isfinite(k)) or not np.all(np.isfinite(pk)) or np.any(pk <= 0.0):
            raise ValueError("CAMB returned a non-finite or non-positive power spectrum.")

        lnk = np.log(k)
        k.setflags(write=False)
        lnk.setflags(write=False)
        pk.setflags(write=False)
        object.__setattr__(self, "_k", k)
        object.__setattr__(self, "_lnk", lnk)
        object.__setattr__(self, "_pk", pk)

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
        """Return the dimensionless Hubble parameter."""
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

    @staticmethod
    def _window(x):
        """Evaluate the spherical top-hat window, using a series near zero."""
        x = np.asarray(x, dtype=float)
        small = np.abs(x) < 1e-2
        xs = np.where(small, 1.0, x)
        w = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / xs**3
        return np.where(small, 1.0 - x**2 / 10.0 + x**4 / 280.0, w)

    @staticmethod
    def _dwindow(x):
        """Evaluate the derivative of the spherical top-hat window."""
        x = np.asarray(x, dtype=float)
        small = np.abs(x) < 5e-2
        xs = np.where(small, 1.0, x)
        dw = 3.0 * (
            xs**2 * np.sin(xs) - 3.0 * np.sin(xs) + 3.0 * xs * np.cos(xs)
        ) / xs**4
        return np.where(
            small,
            -x / 5.0 + x**3 / 70.0 - x**5 / 2520.0,
            dw,
        )

    def _sigma2(self, R: float) -> float:
        window = self._window(self._k * R)
        return float(
            trapezoid(
                self._pk * window**2 * self._k**3 / (2.0 * np.pi**2),
                self._lnk,
            )
        )

    def _dsigma2_dR(self, R: float) -> float:
        x = self._k * R
        window = self._window(x)
        dwindow = self._dwindow(x)
        return float(
            trapezoid(
                self._pk
                * 2.0
                * window
                * self._k
                * dwindow
                * self._k**3
                / (2.0 * np.pi**2),
                self._lnk,
            )
        )

    def power_spectrum(self, k):
        """Evaluate the normalized spectrum in cubic Mpc at ``k`` in Mpc^-1.

        Wavenumbers must be finite, positive, and within the precomputed range
        ``[k_min, k_max]``.
        """
        values = np.asarray(k, dtype=float)
        if (
            not np.all(np.isfinite(values))
            or np.any(values < self._k[0])
            or np.any(values > self._k[-1])
        ):
            raise ValueError("k must be finite and within the precomputed range.")
        result = np.exp(np.interp(np.log(values), self._lnk, np.log(self._pk)))
        return float(result) if values.ndim == 0 else result

    def sigma(self, R: float, z: float = 0.0) -> float:
        """
        Evaluate the CAMB RMS density fluctuation ``sigma(R, z)``.
    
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
            If ``R`` is not strictly positive.
        """
        if not np.isfinite(R) or R <= 0.0:
            raise ValueError("R must be finite and positive.")
        return float(np.sqrt(self._sigma2(R))) * self.growth_factor(z)

    def dsigma_dR(self, R: float, z: float = 0.0) -> float:
        """
        Evaluate ``d sigma(R, z) / dR`` for the CAMB spectrum.
    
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
        if not np.isfinite(R) or R <= 0.0:
            raise ValueError("R must be finite and positive.")
        sigma = self.sigma(R)
        return self._dsigma2_dR(R) / (2.0 * sigma) * self.growth_factor(z)

    def growth_factor(self, z):
        """
        Evaluate the linear growth factor normalized to ``D(0) = 1``.
    
        Parameters
        ----------
        z : float or array-like
            Redshift at which to evaluate the growth factor.
        cosmology : Cosmology, default=PLANCK2018
            Cosmology used in the growth calculation.
    
        Returns
        -------
        float or numpy.ndarray
            Linear growth factor at ``z``.
        """
        return self.cosmology.growth_factor(z)
