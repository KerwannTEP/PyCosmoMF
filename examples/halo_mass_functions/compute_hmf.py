"""Compute unconditional PS and ST halo mass functions with EH98.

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
REDSHIFTS = (9.0, 10.5, 12.0, 14.5)
MASS_MIN_MSUN_OVER_H = 1e8
MASS_MAX_MSUN_OVER_H = 1e16
N_MASS = 800

K_MIN_MPC_INV = 1e-4
K_MAX_MPC_INV = 1e4
N_K = 5000

_WORKER_MASSES: np.ndarray | None = None
_WORKER_POWER: EH98PowerSpectrum | None = None


@dataclass(frozen=True)
class GrowthScaledSigmaProvider:
    """Evaluate the EH98 sigma relation at a specified redshift."""

    base: EH98PowerSpectrum
    redshift: float

    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology used by EH98."""
        return self.base.cosmology

    @property
    def growth_factor(self) -> float:
        """Return the linear growth factor normalized to ``D(0) = 1``."""
        return float(self.cosmology.growth_factor(self.redshift))

    def sigma(self, radius: float) -> float:
        """Return sigma at the comoving radius in Mpc."""
        return self.growth_factor * self.base.sigma(radius)

    def dsigma_dR(self, radius: float) -> float:
        """Return the radius derivative of sigma in inverse Mpc."""
        return self.growth_factor * self.base.dsigma_dR(radius)


def _make_cosmology() -> Cosmology:
    """Build the cosmology used for the notebook's HMF comparison."""
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H_REDUCED,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Notebook cosmology",
    )


def _initialize_worker(masses: np.ndarray) -> None:
    """Initialize each worker with physical masses and an EH98 spectrum."""
    global _WORKER_MASSES, _WORKER_POWER
    _WORKER_MASSES = masses
    _WORKER_POWER = EH98PowerSpectrum(
        cosmology=_make_cosmology(),
        lnk_min=float(np.log(K_MIN_MPC_INV)),
        lnk_max=float(np.log(K_MAX_MPC_INV)),
        n_k=N_K,
    )


def _compute_hmf_for_redshift(
    redshift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return physical dn/dM curves (Mpc^-3 Msun^-1) for PS and ST."""
    if _WORKER_MASSES is None or _WORKER_POWER is None:
        raise RuntimeError("HMF worker was not initialized.")

    power = GrowthScaledSigmaProvider(_WORKER_POWER, redshift)
    press_schechter = PressSchechterHaloMassFunction(
        crossing=PressSchechterFunction(delta_c=DELTA_C),
        power=power,
    )
    sheth_tormen = ShethTormenHaloMassFunction(
        crossing=ShethTormenFunction(
            barrier=ShethTormenBarrier(delta_c=DELTA_C)
        ),
        power=power,
    )

    ps = np.array(
        [
            press_schechter.dndM_unconditional(float(mass))
            for mass in _WORKER_MASSES
        ]
    )
    st = np.array(
        [
            sheth_tormen.dndM_unconditional(float(mass))
            for mass in _WORKER_MASSES
        ]
    )
    return ps, st


def main() -> None:
    """Compute and plot dn/dM over mass and redshift using EH98."""
    # h-scaled mass grid (Msun/h) and the matching physical masses (Msun).
    masses_msun_over_h = np.geomspace(
        MASS_MIN_MSUN_OVER_H, MASS_MAX_MSUN_OVER_H, N_MASS
    )
    masses_msun = masses_msun_over_h / H_REDUCED

    with ProcessPoolExecutor(
        max_workers=min(len(REDSHIFTS), os.cpu_count() or 1),
        initializer=_initialize_worker,
        initargs=(masses_msun,),
    ) as executor:
        hmf_results = list(
            executor.map(_compute_hmf_for_redshift, REDSHIFTS)
        )

    fig, ax = plt.subplots(figsize=(6, 6))
    colormap = cm.turbo_r
    color_norm = Normalize(vmin=8.6, vmax=15.0)
    colors = colormap(color_norm(REDSHIFTS))

    # dn/dM [(Mpc/h)^-3 (Msun/h)^-1] = dn/dM_phys / h^4
    for color, (ps, st) in zip(colors, hmf_results):
        ax.loglog(
            masses_msun_over_h,
            st / H_REDUCED**4,
            "--",
            color=color,
            linewidth=2,
        )
        ax.loglog(
            masses_msun_over_h,
            ps / H_REDUCED**4,
            "-",
            color=color,
            linewidth=2,
        )

    colorbar = fig.colorbar(
        cm.ScalarMappable(cmap=colormap, norm=color_norm),
        ax=ax,
    )
    colorbar.set_label("Redshift")
    ax.loglog([], [], "--", label="ST", color="blue")
    ax.loglog([], [], "-", label="PS", color="blue")
    ax.set_xlim(5e9, 2e12)
    ax.set_ylim(1e-18, 1e-12)
    ax.set_xlabel(r"Mass [$M_\odot/h$]")
    ax.set_ylabel(
        r"$dn/dM$ [$(\mathrm{Mpc}/h)^{-3}\,(M_\odot/h)^{-1}$]"
    )
    ax.legend()

    fig.tight_layout()
    output = (
        Path(__file__).resolve().parents[2]
        / "saved_results"
        / "misc"
        / "unconditional_hmf_ps_st_eh98.svg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {output}")
    plt.show()


if __name__ == "__main__":
    main()