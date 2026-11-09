"""Cosmology class and presets (Planck 2018, Yoshida et al. 2003)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

# Physical constants
C_LIGHT = 299792.458       # km / s
G_NEWTON = 4.30091727e-9   # Mpc (km/s)^2 / Msun


@dataclass(frozen=True)
class Cosmology:
    """
    Background cosmology (matter + Lambda, optional curvature).

    Independent parameters are stored as physical densities (omega_x h^2)
    where that is what the data constrain. Dark energy follows from closure:
    Omega_DE = 1 - Omega_m - Omega_k.

    Units: H0 in km/s/Mpc, distances in Mpc, densities in Msun/Mpc^3.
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
        """Build from dimensionless density parameters Omega_m, Omega_b."""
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
        return 100.0 * self.h

    @property
    def H0_mpc_inv(self) -> float:
        return self.H0 / C_LIGHT

    @property
    def omega_m(self) -> float:
        return self.omega_m_h2 / self.h**2

    @property
    def omega_b(self) -> float:
        return self.omega_b_h2 / self.h**2

    @property
    def omega_c(self) -> float:
        return self.omega_m - self.omega_b

    @property
    def omega_c_h2(self) -> float:
        return self.omega_m_h2 - self.omega_b_h2

    @property
    def omega_de(self) -> float:
        return 1.0 - self.omega_m - self.omega_k

    @property
    def omega_de_h2(self) -> float:
        return self.omega_de * self.h**2

    @property
    def baryon_fraction(self) -> float:
        return self.omega_b / self.omega_m

    @cached_property
    def rho_crit_0(self) -> float:
        """Critical density today, Msun / Mpc^3."""
        return 3.0 * self.H0**2 / (8.0 * math.pi * G_NEWTON)

    @property
    def rho_m_0(self) -> float:
        """Mean comoving matter density, Msun / Mpc^3."""
        return self.omega_m * self.rho_crit_0

    # ---------------------------- background ---------------------------------
    def E2(self, z):
        """(H(z)/H0)^2."""
        z = np.asarray(z, dtype=float)
        a_inv = 1.0 + z
        return (
            self.omega_m * a_inv**3
            + self.omega_k * a_inv**2
            + self.omega_de
        )

    def E(self, z):
        return np.sqrt(self.E2(z))

    def H(self, z):
        """Hubble parameter in km/s/Mpc."""
        return self.H0 * self.E(z)

    def omega_m_z(self, z):
        z = np.asarray(z, dtype=float)
        return self.omega_m * (1.0 + z) ** 3 / self.E2(z)

    def omega_de_z(self, z):
        return self.omega_de / self.E2(z)

    # ------------------------------ growth -----------------------------------
    def growth_suppression(self, z):
        """
        Growth suppression g(z) = D(z)(1+z) (Carroll, Press & Turner 1992
        fitting formula).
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
        """Linear growth factor normalized to D(0) = 1."""
        return self.growth_suppression(z) / self.growth_suppression(0.0)

    def __str__(self) -> str:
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
