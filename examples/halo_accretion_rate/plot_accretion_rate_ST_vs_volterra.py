"""Compare ST analytic and Volterra halo accretion rates in four panels."""

import os
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.constants import Cosmology
from pycosmomf.density.density_fluctuations_eisentein1998 import EH98PowerSpectrum
from pycosmomf.halo_accretion_rate import (
    PressSchechterHaloAccretionRate,
    ShethTormenHaloAccretionRate,
    VolterraHaloAccretionRate,
)

H0 = 70.0
H_REDUCED = H0 / 100.0
OMEGA_M = 0.3
OMEGA_B = 0.022 / H_REDUCED**2
SIGMA8 = 0.93
N_S = 0.96
TCMB = 2.7255
EPSZ = 1e-5
NB_S = 200 #100


def _make_cosmology() -> Cosmology:
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H_REDUCED,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Paper cosmology (Omega_m=0.3, h=0.7, sigma8=0.93)",
    )


_ST_RATE = None
_VOLTERRA_RATE = None
_PS_RATE = None


def _init_worker():
    global _ST_RATE, _VOLTERRA_RATE, _PS_RATE
    cosmology = _make_cosmology()
    power = EH98PowerSpectrum(cosmology=cosmology)
    _ST_RATE = ShethTormenHaloAccretionRate(power=power)
    _VOLTERRA_RATE = VolterraHaloAccretionRate(
        barrier=ShethTormenBarrier(),
        power=power,
        nbS=NB_S,
    )
    _PS_RATE = PressSchechterHaloAccretionRate(power=power)


def _task_d2R(args):
    M1, z1, M2 = args
    return (
        _ST_RATE.d2R_dlnadlndM(M1, z1, M2, EPSZ),
        _VOLTERRA_RATE.d2R_dlnadlndM(M1, z1, M2, EPSZ),
        _PS_RATE.d2R_dlnadlndM(M1, z1, M2, EPSZ),
    )


def _task_total(args):
    z1, M2 = args
    return (
        _ST_RATE.halo_mass_accretion_rate(z1, M2, epsz=EPSZ),
        _VOLTERRA_RATE.halo_mass_accretion_rate(z1, M2, epsz=EPSZ),
        _PS_RATE.halo_mass_accretion_rate(z1, M2, epsz=EPSZ),
    )


def main():
    cosmology = _make_cosmology()
    n_proc = min(os.cpu_count() or 1, 8)

    dM_over_M2 = np.logspace(-3, 5, 50)
    Mstar = 1e13 / H_REDUCED
    listM2 = np.array([1e-2, 1e-1, 1e0, 1e1, 1e2]) * Mstar
    listM2h_tot = np.logspace(10, 15, 50)
    listM2_tot = listM2h_tot / H_REDUCED
    listz = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    with Pool(processes=n_proc, initializer=_init_worker) as pool:
        tasks = [
            (M2 * (x + 1.0), 0.0, M2)
            for M2 in listM2
            for x in dM_over_M2
        ]
        rates = np.asarray(pool.map(_task_d2R, tasks, chunksize=1))
        rates = rates.reshape(len(listM2), len(dM_over_M2), 3)

        tasks = [(z1, M2) for z1 in listz for M2 in listM2_tot]
        total_rates = np.asarray(pool.map(_task_total, tasks, chunksize=1))
        total_rates = total_rates.reshape(len(listz), len(listM2_tot), 3)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax1, ax3, ax2, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for index, (M2, model_rates) in enumerate(zip(listM2, rates)):
        exponent = np.log10(M2 / Mstar)
        color = colors[index % len(colors)]
        ax1.loglog(
            dM_over_M2,
            model_rates[:, 0],
            color=color,
            linestyle="-",
            label=f"M_2 = 10^{exponent:.0f} M_star (ST)",
        )
        ax1.loglog(
            dM_over_M2,
            model_rates[:, 1],
            color=color,
            linestyle="--",
            label=f"M_2 = 10^{exponent:.0f} M_star (Volterra)",
        )
        ax1.loglog(
            dM_over_M2,
            model_rates[:, 2],
            color=color,
            linestyle=":",
            label=f"M_2 = 10^{exponent:.0f} M_star (PS)",
        )
    ax1.set_xlabel(r"$(M_1-M_2)/M_2$", fontsize=12)
    ax1.set_ylabel(r"$d^2R/dln\Delta M dlna$", fontsize=12)
    ax1.set_xlim(1e-3, 1e5)
    ax1.set_ylim(1e-2, 3e1)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=7, loc="upper right", ncol=3)

    for index, (M2, model_rates) in enumerate(zip(listM2, rates)):
        exponent = np.log10(M2 / Mstar)
        color = colors[index % len(colors)]
        ax2.loglog(
            dM_over_M2,
            dM_over_M2 * model_rates[:, 0],
            color=color,
            linestyle="-",
            label=f"M_2 = 10^{exponent:.0f} M_star (ST)",
        )
        ax2.loglog(
            dM_over_M2,
            dM_over_M2 * model_rates[:, 1],
            color=color,
            linestyle="--",
            label=f"M_2 = 10^{exponent:.0f} M_star (Volterra)",
        )
        ax2.loglog(
            dM_over_M2,
            dM_over_M2 * model_rates[:, 2],
            color=color,
            linestyle=":",
            label=f"M_2 = 10^{exponent:.0f} M_star (PS)",
        )
    ax2.set_xlabel(r"$(M_1-M_2)/M_2$", fontsize=12)
    ax2.set_ylabel(r"$(M_1-M_2)/M_2 \ d^2R/dln\Delta M dlna$", fontsize=12)
    ax2.set_xlim(1e-3, 1e5)
    ax2.set_ylim(1e-2, 2e2)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=7, loc="upper left", ncol=3)

    for index, (z1, model_rates) in enumerate(zip(listz, total_rates)):
        color = colors[index % len(colors)]
        ax3.loglog(
            listM2h_tot,
            model_rates[:, 0],
            color=color,
            linestyle="-",
            label=f"z1 = {z1} (ST)",
        )
        ax3.loglog(
            listM2h_tot,
            model_rates[:, 1],
            color=color,
            linestyle="--",
            label=f"z1 = {z1} (Volterra)",
        )
        ax3.loglog(
            listM2h_tot,
            model_rates[:, 2],
            color=color,
            linestyle=":",
            label=f"z1 = {z1} (PS)",
        )
    ax3.set_xlabel(r"$M_{\mathrm{init}} \ [M_\odot/h]$", fontsize=12)
    ax3.set_ylabel(
        r"$\mathrm{Fractional \ mass \ accretion\ rate \ } "
        r"[\Delta M/M_{\mathrm{init}}]$",
        fontsize=12,
    )
    ax3.set_xlim(1e10, 1e15)
    ax3.set_ylim(1e0, 3e3)
    ax3.grid(True, which="both", alpha=0.3)
    ax3.legend(fontsize=7, loc="upper right", ncol=3)

    for index, (z1, model_rates) in enumerate(zip(listz, total_rates)):
        color = colors[index % len(colors)]
        ax4.loglog(
            listM2h_tot,
            cosmology.H_Myr(z1) * model_rates[:, 0],
            color=color,
            linestyle="-",
            label=f"z1 = {z1} (ST)",
        )
        ax4.loglog(
            listM2h_tot,
            cosmology.H_Myr(z1) * model_rates[:, 1],
            color=color,
            linestyle="--",
            label=f"z1 = {z1} (Volterra)",
        )
        ax4.loglog(
            listM2h_tot,
            cosmology.H_Myr(z1) * model_rates[:, 2],
            color=color,
            linestyle=":",
            label=f"z1 = {z1} (PS)",
        )
    ax4.set_xlabel(r"$M_{\mathrm{init}} \ [M_\odot/h]$", fontsize=12)
    ax4.set_ylabel(
        r"$\mathrm{Fractional \ mass \ accretion\ rate \ } "
        r"[\Delta M/M_{\mathrm{init}}/\mathrm{Myr}]$",
        fontsize=12,
    )
    ax4.set_xlim(1e10, 1e15)
    ax4.set_ylim(5e-5, 3e-1)
    ax4.grid(True, which="both", alpha=0.3)
    ax4.legend(fontsize=7, loc="upper right", ncol=3)

    fig.tight_layout()
    fig.savefig("accretion_rates_ST_vs_Volterra.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
