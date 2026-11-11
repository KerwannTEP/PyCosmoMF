"""Reproduce the notebook's conditional HMF plot using PyCosmoMF and EH98.

The library works in physical units (Msun, Mpc). The plot uses the h-scaled
convention: M in Msun/h and dn/dM in (Mpc/h)^-3 (Msun/h)^-1.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.constants import Cosmology
from pycosmomf.crossing_laws import PressSchechterFunction, ShethTormenFunction
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.halo_mass_functions import (
    PressSchechterHaloMassFunction,
    ShethTormenHaloMassFunction,
)

H0 = 67.0
H_REDUCED = H0 / 100.0
TCMB = 2.7255
SIGMA8 = 0.8344
N_S = 0.96
OMEGA_B = 0.049
OMEGA_M = 0.3175
DELTA_C = 1.68647
Z_HIRRAH21 = 9.48
REGION_RADIUS_MPC = 5.0
MIN_MASS_MSUN_OVER_H = 1e9
N_MASS_GRID = 500
K_MIN_H_MPC = 1e-4
K_MAX_H_MPC = 1e3
N_K = 500
DELTA_RANGE = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])

_WORKER_MASSES: np.ndarray | None = None
_WORKER_REGION_MASS: float | None = None
_WORKER_EPS: PressSchechterHaloMassFunction | None = None
_WORKER_ST: ShethTormenHaloMassFunction | None = None


@dataclass(frozen=True)
class GrowthScaledSigmaProvider:
    """Scale the redshift-zero EH98 sigma relation to the requested redshift."""

    base: EH98PowerSpectrum

    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology used by the underlying spectrum."""
        return self.base.cosmology

    @property
    def growth_factor(self) -> float:
        """Return the linear growth factor normalized to ``D(0) = 1``."""
        return float(self.cosmology.growth_factor(Z_HIRRAH21))

    def sigma(self, radius: float) -> float:
        """Return sigma at the comoving radius in Mpc."""
        return self.growth_factor * self.base.sigma(radius)

    def dsigma_dR(self, radius: float) -> float:
        """Return the radius derivative of sigma in inverse Mpc."""
        return self.growth_factor * self.base.dsigma_dR(radius)


@dataclass(frozen=True)
class ScaledSigmaProvider:
    """Apply the notebook's 5% sigma boost to halo scales only."""

    base: GrowthScaledSigmaProvider
    scale_radius: float
    sigma_scale: float = 1.05

    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology used by the underlying spectrum."""
        return self.base.cosmology

    def sigma(self, radius: float) -> float:
        """Return boosted sigma below the conditioning radius."""
        is_halo_scale = radius < self.scale_radius * (1.0 - 1e-12)
        scale = self.sigma_scale if is_halo_scale else 1.0
        return scale * self.base.sigma(radius)

    def dsigma_dR(self, radius: float) -> float:
        """Return the derivative without the separate 5% sigma boost."""
        return self.base.dsigma_dR(radius)


def compute_delta_linear(delta_nonlinear: float) -> float:
    """Convert nonlinear overdensity using the notebook's fitting formula."""
    return DELTA_C / 1.68647 * (
        1.68647
        - 1.35 / (1.0 + delta_nonlinear) ** (2.0 / 3.0)
        - 1.12431 / (1.0 + delta_nonlinear) ** 0.5
        + 0.78785 / (1.0 + delta_nonlinear) ** 0.58661
    )


def _make_cosmology() -> Cosmology:
    """Build the notebook cosmology from its listed parameters."""
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H_REDUCED,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Notebook cosmology",
    )


def _make_power_spectrum() -> EH98PowerSpectrum:
    """Create EH98 on the notebook's CAMB wavenumber range and grid size."""
    return EH98PowerSpectrum(
        cosmology=_make_cosmology(),
        lnk_min=float(np.log(K_MIN_H_MPC * H_REDUCED)),
        lnk_max=float(np.log(K_MAX_H_MPC * H_REDUCED)),
        n_k=N_K,
    )


def _initialize_worker(masses: np.ndarray, region_mass: float) -> None:
    """Initialize workers with physical masses and conditional HMFs."""
    global _WORKER_MASSES, _WORKER_REGION_MASS, _WORKER_EPS, _WORKER_ST

    power = GrowthScaledSigmaProvider(_make_power_spectrum())
    _WORKER_MASSES = masses
    _WORKER_REGION_MASS = region_mass
    _WORKER_EPS = PressSchechterHaloMassFunction(
        crossing=PressSchechterFunction(delta_c=DELTA_C),
        power=ScaledSigmaProvider(power, REGION_RADIUS_MPC),
    )
    _WORKER_ST = ShethTormenHaloMassFunction(
        crossing=ShethTormenFunction(
            barrier=ShethTormenBarrier(
                a=0.707,
                beta=0.485,
                gamma=0.615,
                delta_c=DELTA_C,
            ),
            nmax=5,
            p=0.3,
        ),
        power=power,
    )


def _compute_curves(
    delta_linear: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return physical dn/dM curves (Mpc^-3 Msun^-1) for EPS and ST."""
    if (
        _WORKER_MASSES is None
        or _WORKER_REGION_MASS is None
        or _WORKER_EPS is None
        or _WORKER_ST is None
    ):
        raise RuntimeError("HMF worker was not initialized.")

    eps = np.array(
        [
            _WORKER_EPS.dndM_conditional(
                float(mass),
                _WORKER_REGION_MASS,
                delta_linear,
            )
            for mass in _WORKER_MASSES
        ]
    )
    st = np.array(
        [
            _WORKER_ST.dndM_conditional(
                float(mass),
                _WORKER_REGION_MASS,
                delta_linear,
            )
            for mass in _WORKER_MASSES
        ]
    )
    return eps, st


def main() -> None:
    """Calculate and plot the notebook's EPS-scaled and conditional-ST CMFs."""
    cosmology = _make_cosmology()
    # Physical Msun: rho_m_0 is in Msun / Mpc^3 and the radius is in Mpc.
    region_mass = (
        4.0
        / 3.0
        * np.pi
        * cosmology.rho_m_0
        * REGION_RADIUS_MPC**3
    )

    # h-scaled mass grid (Msun/h) and the matching physical masses (Msun).
    # The last point (the region mass itself) is dropped.
    masses_msun_over_h = np.geomspace(
        MIN_MASS_MSUN_OVER_H,
        region_mass * H_REDUCED,
        N_MASS_GRID,
    )[:-1]
    masses_msun = masses_msun_over_h / H_REDUCED

    delta_linear_values = np.array(
        [compute_delta_linear(value) for value in DELTA_RANGE]
    )
    with ProcessPoolExecutor(
        max_workers=min(len(delta_linear_values), os.cpu_count() or 1),
        initializer=_initialize_worker,
        initargs=(masses_msun, region_mass),  # physical quantities
    ) as executor:
        curves = list(executor.map(_compute_curves, delta_linear_values))

    # The notebook colors by DELTA_RANGE directly, although it labels the bar
    # delta_L and converts DELTA_RANGE before computing the CMFs.
    colormap = cm.turbo_r
    color_norm = Normalize(vmin=-0.5, vmax=0.5)
    colors = colormap(color_norm(DELTA_RANGE))

    fig, ax = plt.subplots(figsize=(6, 6))
    # dn/dM [(Mpc/h)^-3 (Msun/h)^-1] = dn/dM_phys / h^4
    for (eps_values, st_values), color in zip(curves, colors):
        ax.loglog(
            masses_msun_over_h,
            eps_values / H_REDUCED**4,
            "-",
            color=color,
        )
        ax.loglog(
            masses_msun_over_h,
            st_values / H_REDUCED**4,
            "--",
            color=color,
        )

    colorbar = fig.colorbar(
        cm.ScalarMappable(cmap=colormap, norm=color_norm),
        ax=ax,
    )
    colorbar.set_label(r"$\delta_L$")
    ax.loglog([], [], "--", label="ST", color="darkred")
    ax.loglog([], [], "-", label="EPS (scaled)", color="darkred")
    ax.set_xlim(4e9, 2e11)
    ax.set_ylim(1e-15, 1e-10)
    ax.set_xlabel(r"Mass [$M_\odot/h$]")
    ax.set_ylabel(
        r"$dn/dM$ [$(\mathrm{Mpc}/h)^{-3}\,(M_\odot/h)^{-1}$]"
    )
    ax.legend(fontsize=16)

    fig.tight_layout()
    output = Path(__file__).with_name("my_cmf_z948_reproduction.svg")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {output}")
    plt.show()


if __name__ == "__main__":
    main()