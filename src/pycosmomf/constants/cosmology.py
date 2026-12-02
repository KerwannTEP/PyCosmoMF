"""Cosmology class and presets (Planck 2018, Yoshida et al. 2003)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

# Physical constants
C_LIGHT = 299792.458       # km / s
G_NEWTON = 4.30091727e-9   # Mpc (km/s)^2 / Msun
KM_S_MPC_TO_PER_MYR = 3.15576e13 / 3.0856775814913673e19   # ≈ 1.022712e-6

@dataclass(frozen=True)
class Cosmology:
    """
    Matter-plus-dark-energy background cosmology with optional curvature.

    Independent densities are stored as physical densities (``Omega_x h^2``).
    Dark energy is determined by closure: ``Omega_de = 1 - Omega_m - Omega_k``.

    Parameters
    ----------
    h : float
        Dimensionless Hubble parameter, where ``H0 = 100 h`` km/s/Mpc.
    omega_b_h2 : float
        Physical baryon density, ``Omega_b h**2``.
    omega_m_h2 : float
        Physical total matter density, ``Omega_m h**2``.
    n_s : float
        Scalar spectral index.
    sigma8 : float
        RMS density fluctuation in spheres of radius 8 ``h**-1`` Mpc.
    omega_k : float, default=0.0
        Curvature density parameter.
    t_cmb : float, default=2.7255
        CMB temperature in kelvin.
    name : str, default=""
        Optional name for the cosmology.

    Notes
    -----
    The Hubble parameter is in km/s/Mpc, distances are in Mpc, and densities
    are in solar masses per cubic Mpc.
    """

    h: float
    omega_b_h2: float
    omega_m_h2: float
    n_s: float
    sigma8: float
    omega_k: float = 0.0
    t_cmb: float = 2.7255
    name: str = ""

    # ----------------------------- constructors ------------------------------
    @classmethod
    def from_omegas(
        cls,
        omega_m: float,
        omega_b: float,
        h: float,
        n_s: float,
        sigma8: float,
        omega_k: float = 0.0,
        t_cmb: float = 2.7255,
        name: str = "",
    ) -> "Cosmology":
        """
        Construct a cosmology from dimensionless density parameters.

        Parameters
        ----------
        omega_m : float
            Total matter density parameter, ``Omega_m``.
        omega_b : float
            Baryon density parameter, ``Omega_b``.
        h : float
            Dimensionless Hubble parameter.
        n_s : float
            Scalar spectral index.
        sigma8 : float
            RMS density fluctuation in spheres of radius 8 ``h**-1`` Mpc.
        omega_k : float, default=0.0
            Curvature density parameter.
        t_cmb : float, default=2.7255
            CMB temperature in kelvin.
        name : str, default=""
            Optional name for the cosmology.

        Returns
        -------
        Cosmology
            The cosmology with physical densities derived from the supplied
            density parameters and ``h``.
        """
        return cls(
            h=h,
            omega_b_h2=omega_b * h**2,
            omega_m_h2=omega_m * h**2,
            n_s=n_s,
            sigma8=sigma8,
            omega_k=omega_k,
            t_cmb=t_cmb,
            name=name,
        )

    # ------------------------- derived parameters ----------------------------
    @property
    def H0(self) -> float:
        """Return the present-day Hubble parameter in km/s/Mpc."""
        return 100.0 * self.h

    @property
    def H0_mpc_inv(self) -> float:
        """Return the present-day Hubble parameter divided by light speed.

        The result is in inverse megaparsecs.
        """
        return self.H0 / C_LIGHT

    @property
    def omega_m(self) -> float:
        """Return the dimensionless total matter density parameter."""
        return self.omega_m_h2 / self.h**2

    @property
    def omega_b(self) -> float:
        """Return the dimensionless baryon density parameter."""
        return self.omega_b_h2 / self.h**2

    @property
    def omega_c(self) -> float:
        """Return the dimensionless cold dark matter density parameter."""
        return self.omega_m - self.omega_b

    @property
    def omega_c_h2(self) -> float:
        """Return the physical cold dark matter density, ``Omega_c h**2``."""
        return self.omega_m_h2 - self.omega_b_h2

    @property
    def omega_de(self) -> float:
        """Return the dark energy density parameter from the closure relation."""
        return 1.0 - self.omega_m - self.omega_k

    @property
    def omega_de_h2(self) -> float:
        """Return the physical dark energy density, ``Omega_de h**2``."""
        return self.omega_de * self.h**2

    @property
    def baryon_fraction(self) -> float:
        """Return the fraction of total matter in baryons."""
        return self.omega_b / self.omega_m

    @cached_property
    def rho_crit_0(self) -> float:
        """Return the present-day critical density in solar masses per Mpc^3."""
        return 3.0 * self.H0**2 / (8.0 * math.pi * G_NEWTON)

    @property
    def rho_m_0(self) -> float:
        """Return the present-day mean comoving matter density.

        The result is in solar masses per cubic Mpc.
        """
        return self.omega_m * self.rho_crit_0

    # ---------------------------- background ---------------------------------
    def E2(self, z):
        """Return the squared normalized Hubble parameter, ``(H(z) / H0)**2``."""
        z = np.asarray(z, dtype=float)
        a_inv = 1.0 + z
        return (
            self.omega_m * a_inv**3
            + self.omega_k * a_inv**2
            + self.omega_de
        )

    def E(self, z):
        """Return the normalized Hubble parameter, ``H(z) / H0``."""
        return np.sqrt(self.E2(z))

    def H(self, z):
        """Return the Hubble parameter at redshift ``z`` in km/s/Mpc."""
        return self.H0 * self.E(z)
    
    def H_Myr(self, z):
        """Return the Hubble parameter at redshift ``z`` in Myr^-1."""
        return self.H(z) * KM_S_MPC_TO_PER_MYR

    def omega_m_z(self, z):
        """Return the matter density parameter at redshift ``z``."""
        z = np.asarray(z, dtype=float)
        return self.omega_m * (1.0 + z) ** 3 / self.E2(z)

    def omega_de_z(self, z):
        """Return the dark energy density parameter at redshift ``z``."""
        return self.omega_de / self.E2(z)

    # ------------------------------ growth -----------------------------------
    def growth_suppression(self, z):
        """
        Return the growth suppression factor ``g(z) = D(z) * (1 + z)``.

        Uses the Carroll, Press & Turner (1992) fitting formula.

        Parameters
        ----------
        z : float or array-like
            Redshift at which to evaluate the growth suppression factor.

        Returns
        -------
        float or numpy.ndarray
            Growth suppression factor at ``z``.
        """
        z = np.asarray(z, dtype=float)
        Om = self.omega_m_z(z)
        Ode = self.omega_de_z(z)

        return (
            5.0 / (2.0 * (1.0 + z))
            * Om
            / (Om ** (4.0 / 7.0) - Ode + (1.0 + Om / 2.0) * (1.0 + Ode / 70.0))
        )

    def growth_factor(self, z):
        """
        Return the linear growth factor normalized to ``D(0) = 1``.

        Parameters
        ----------
        z : float or array-like
            Redshift at which to evaluate the growth factor.

        Returns
        -------
        float or numpy.ndarray
            Normalized linear growth factor at ``z``.
        """
        return self.growth_suppression(z) / self.growth_suppression(0.0)

    def growth_factor_derivative(self, z):
        """Return the redshift derivative of the normalized growth factor.

        Differentiates the same Carroll, Press & Turner fitting formula used
        by :meth:`growth_factor`, including the curvature contribution.

        Parameters
        ----------
        z : float or array-like
            Redshift at which to evaluate the derivative.

        Returns
        -------
        float or numpy.ndarray
            Derivative ``dD/dz`` at ``z``.
        """
        z = np.asarray(z, dtype=float)
        one_plus_z = 1.0 + z
        expansion_squared = self.E2(z)
        expansion_derivative = (
            3.0 * self.omega_m * one_plus_z**2
            + 2.0 * self.omega_k * one_plus_z
        )
        matter = self.omega_m_z(z)
        dark_energy = self.omega_de_z(z)
        matter_derivative = matter * (
            3.0 / one_plus_z - expansion_derivative / expansion_squared
        )
        dark_energy_derivative = -dark_energy * expansion_derivative / expansion_squared
        denominator = (
            matter ** (4.0 / 7.0)
            - dark_energy
            + (1.0 + matter / 2.0) * (1.0 + dark_energy / 70.0)
        )
        denominator_derivative = (
            (4.0 / 7.0) * matter ** (-3.0 / 7.0) * matter_derivative
            - dark_energy_derivative
            + 0.5 * matter_derivative * (1.0 + dark_energy / 70.0)
            + (1.0 + matter / 2.0) * dark_energy_derivative / 70.0
        )
        return self.growth_factor(z) * (
            matter_derivative / matter
            - 1.0 / one_plus_z
            - denominator_derivative / denominator
        )

    def __str__(self) -> str:
        """Return a concise summary of the cosmological parameters."""
        return (
            f"Cosmology({self.name or 'unnamed'}: h={self.h:.4f}, "
            f"Om={self.omega_m:.4f}, Ob={self.omega_b:.4f}, "
            f"Ode={self.omega_de:.4f}, ns={self.n_s}, sigma8={self.sigma8})"
        )


# ------------------------------- presets -------------------------------------
PLANCK2018 = Cosmology(
    h=0.6732,
    omega_b_h2=0.022383,
    omega_m_h2=0.14314,
    n_s=0.96605,
    sigma8=0.8120,
    t_cmb=2.7255,
    name="Planck2018",
)

YOSHIDA2003 = Cosmology.from_omegas(
    omega_m=0.3,
    omega_b=0.04,
    h=0.7,
    n_s=1.0,
    sigma8=0.9,
    t_cmb=2.725,
    name="Yoshida2003",
)

__all__ = [
    "Cosmology", "PLANCK2018", "YOSHIDA2003",
]
