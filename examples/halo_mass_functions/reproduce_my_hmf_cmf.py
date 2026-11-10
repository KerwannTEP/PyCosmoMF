"""Reproduce the notebook's PS/ST redshift comparison with PyCosmoMF."""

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
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.crossing_laws import PressSchechterFunction, ShethTormenFunction
from pycosmomf.halo_mass_functions import (
    PressSchechterHaloMassFunction,
    ShethTormenHaloMassFunction,
)

H0 = 67.0
H = H0 / 100.0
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

_WORKER_MASSES: np.ndarray | None = None
_WORKER_POWER: EH98PowerSpectrum | None = None


@dataclass(frozen=True)
class GrowthScaledSigmaProvider:
    """Apply linear growth to a redshift-zero sigma provider."""

    base: EH98PowerSpectrum
    redshift: float

    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology used by the underlying spectrum."""
        return self.base.cosmology

    @property
    def growth_factor(self) -> float:
        """Return the linear growth factor normalized to ``D(0) = 1``."""
        return float(self.cosmology.growth_factor(self.redshift))

    def sigma(self, radius: float) -> float:
        """Return ``sigma(R, z) = D(z) sigma(R, 0)``."""
        return self.growth_factor * self.base.sigma(radius)

    def dsigma_dR(self, radius: float) -> float:
        """Return the radius derivative of ``sigma(R, z)``."""
        return self.growth_factor * self.base.dsigma_dR(radius)


def _make_cosmology() -> Cosmology:
    """Build the cosmology specified in the notebook."""
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Notebook cosmology",
    )


def _initialize_worker(masses: np.ndarray) -> None:
    """Create reusable mass and power-spectrum state in each worker."""
    global _WORKER_MASSES, _WORKER_POWER
    _WORKER_MASSES = masses
    _WORKER_POWER = EH98PowerSpectrum(cosmology=_make_cosmology())


def _compute_redshift_curves(
    redshift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PS and ST curves for one redshift in a worker process."""
    if _WORKER_MASSES is None or _WORKER_POWER is None:
        raise RuntimeError("HMF worker was not initialized.")

    power_at_redshift = GrowthScaledSigmaProvider(_WORKER_POWER, redshift)
    press_schechter = PressSchechterHaloMassFunction(
        crossing=PressSchechterFunction(delta_c=DELTA_C),
        power=power_at_redshift,
    )
    sheth_tormen = ShethTormenHaloMassFunction(
        crossing=ShethTormenFunction(
            barrier=ShethTormenBarrier(delta_c=DELTA_C)
        ),
        power=power_at_redshift,
    )
    ps_dndm = np.array(
        [
            press_schechter.dndM_unconditional(float(mass))
            for mass in _WORKER_MASSES
        ]
    )
    st_dndm = np.array(
        [
            sheth_tormen.dndM_unconditional(float(mass))
            for mass in _WORKER_MASSES
        ]
    )
    return ps_dndm, st_dndm


def main() -> None:
    """Calculate and plot Press-Schechter and Sheth-Tormen HMFs."""
    masses_msun_over_h = np.geomspace(
        MASS_MIN_MSUN_OVER_H,
        MASS_MAX_MSUN_OVER_H,
        N_MASS,
    )
    masses_msun = masses_msun_over_h / H
    with ProcessPoolExecutor(
        max_workers=min(len(REDSHIFTS), os.cpu_count() or 1),
        initializer=_initialize_worker,
        initargs=(masses_msun,),
    ) as executor:
        redshift_results = list(executor.map(_compute_redshift_curves, REDSHIFTS))

    fig, ax = plt.subplots(figsize=(6, 6))
    colormap = cm.turbo_r
    color_norm = Normalize(vmin=8.6, vmax=15.0)
    colors = colormap(color_norm(REDSHIFTS))

    for color, (ps_dndm, st_dndm) in zip(colors, redshift_results):
        # Match the notebook's M_list*h and n/h**4 plotting expressions.
        ax.loglog(
            masses_msun_over_h * H,
            st_dndm / H**8,
            "--",
            color=color,
            linewidth=2,
        )
        ax.loglog(
            masses_msun_over_h * H,
            ps_dndm / H**8,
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
    ax.set_ylim(1e-18, 1e-12)
    ax.set_xlim(5e9, 2e12)
    ax.set_xlabel(r"Mass [$M_\odot$]")
    ax.set_ylabel(r"$dn/dM$ [Mpc$^{-3}\,M_\odot^{-1}$]")
    ax.legend()

    fig.tight_layout()
    output = (
        Path(__file__).resolve().parents[2]
        / "saved_results"
        / "misc"
        / "my_hmf_reprod_meriot_with_lib.svg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {output}")
    plt.show()


if __name__ == "__main__":
    main()
