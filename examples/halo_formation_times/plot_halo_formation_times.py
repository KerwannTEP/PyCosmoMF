"""Plot the differential probability of halo formation using Press-Schechter theory.

This script reproduces Figure 8 from Section VII.C of https://arxiv.org/pdf/astro-ph/0611454
(Excursion Set Theory). It plots the differential probability dP(a_F)/da_F of halo formation
as a function of the scale factor at formation a_F.

The curves show how the formation-time distribution changes with halo mass,
demonstrating that more massive halos form later on average.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pycosmomf.constants import Cosmology
from pycosmomf.density.density_fluctuations_eisentein1998 import EH98PowerSpectrum
from pycosmomf.crossing_laws.press_schechter import PressSchechterFunction
from pycosmomf.halo_mass_functions.press_schechter import PressSchechterHaloMassFunction
from pycosmomf.halo_formation_times import PressSchechterHaloFormationTime

# Cosmology from the paper: Omega_m=0.3, h=0.7, sigma_8=0.93, Omega_b*h^2=0.022
H0 = 70.0  # h=0.7 => H0 = 70 km/s/Mpc
H_REDUCED = H0 / 100.0
OMEGA_M = 0.3
OMEGA_B = 0.022 / H_REDUCED**2  # Convert Omega_b*h^2 to Omega_b
OMEGA_L = 1.0 - OMEGA_M
SIGMA8 = 0.93
N_S = 0.96  # Typical assumption for LCDM
TCMB = 2.7255

# Characteristic mass scale M* = 10^13/h Msun from the paper
M_STAR = 1.0e13 / H_REDUCED  # 10^13/h Msun

# Halo masses for the curves (in units of M*)
M1_VALUES_IN_M_STAR = np.array([100.0, 10.0, 1.0, 0.1, 0.01])
M1_VALUES_MSUN = M1_VALUES_IN_M_STAR * M_STAR

# Final scale factor (current epoch)
A_FINAL = 1.0

# Scale factor grid for formation
A_F_MIN = 0.2
A_F_MAX = 0.97
N_A_F = 50

# Parameters for numerical integration
MAXITER = 100  # Maximum number of iterations for numerical integration
EPSABS = 1e-3  # Absolute tolerance for numerical integration
EPSREL = 1e-3  # Relative tolerance for numerical integration
EPSA = 1e-2  # Relative step for the numerical derivative

# Line styles for different M1 values: dash-dotted, dashed, solid, dotted, dashed
LINE_STYLES = ["-.", "--", "-", ":", "--"]
LINE_WIDTHS = [2.0, 4.0, 2.0, 2.0, 2.0]

# Per-process formation-time object, built once by _init_worker
_FORMATION = None


def _make_cosmology() -> Cosmology:
    """Build the cosmology from Section VII.C of the paper."""
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H_REDUCED,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Paper cosmology (Omega_m=0.3, h=0.7, sigma8=0.93)",
    )


def _build_formation(cosmology: Cosmology) -> PressSchechterHaloFormationTime:
    """Build the formation-time object for a given cosmology."""
    crossing = PressSchechterFunction(cosmology=cosmology)
    power = EH98PowerSpectrum(cosmology=cosmology)
    return PressSchechterHaloFormationTime(crossing=crossing, power=power)


def _init_worker() -> None:
    """Pool initializer: build the (expensive) objects once per worker process.

    The cosmology is rebuilt inside each worker, so nothing needs to be pickled.
    """
    global _FORMATION
    _FORMATION = _build_formation(_make_cosmology())


def _compute_diff_prob_point(args: tuple[int, int, float, float]) -> tuple[int, int, float]:
    """
    Compute dP/da_F for one (a_f, M1) point.

    Module-level so it is picklable for multiprocessing.

    Parameters
    ----------
    args : tuple
        (i_mass, i_a, a_f, M1): indices into the result array, plus the values.

    Returns
    -------
    tuple[int, int, float]
        (i_mass, i_a, dP/da_F)
    """
    i_mass, i_a, a_f, m1 = args
    try:
        dp_da = _FORMATION.differential_probability_formation(
            a2=float(a_f),
            M1=float(m1),
            a1=A_FINAL,
            epsa=EPSA,
            epsabs=EPSABS,
            epsrel=EPSREL,
            maxiter=MAXITER,
        )
    except Exception as e:
        print(f"Warning: integration failed for a_f={a_f:.3f}, M1={m1:.2e}: {e}")
        dp_da = np.nan  # NaN leaves a gap in the plot instead of a fake zero
    return i_mass, i_a, float(dp_da)


def main() -> None:
    """Compute and plot dP(a_F)/da_F for multiple halo masses."""
    cosmology = _make_cosmology()
    print(f"Using cosmology: {cosmology.name}")
    print(
        f"Omega_m={cosmology.omega_m:.3f}, h={cosmology.h:.3f}, "
        f"sigma_8={cosmology.sigma8:.3f}"
    )
    print(f"M1_VALUES in units of M*={M_STAR:.1e} Msun: {M1_VALUES_IN_M_STAR}")
    print()

    # Scale factor grid
    a_f_values = np.linspace(A_F_MIN, A_F_MAX, N_A_F)

    # All (mass index, a index, a_f, M1) tasks
    tasks = [
        (i_m, i_a, a_f, m1)
        for i_m, m1 in enumerate(M1_VALUES_MSUN)
        for i_a, a_f in enumerate(a_f_values)
    ]

    print(f"Computing {len(tasks)} differential probabilities in parallel...")
    dp_da_grid = np.full((len(M1_VALUES_MSUN), len(a_f_values)), np.nan)

    with ProcessPoolExecutor(
        max_workers=os.cpu_count() or 1,
        initializer=_init_worker,
    ) as executor:
        for i_m, i_a, dp_da in executor.map(_compute_diff_prob_point, tasks, chunksize=5):
            dp_da_grid[i_m, i_a] = dp_da

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    for i_m, (m1, m1_in_mstar, linestyle, linewidth) in enumerate(
        zip(M1_VALUES_MSUN, M1_VALUES_IN_M_STAR, LINE_STYLES, LINE_WIDTHS)
    ):
        print(f"Plotting M1 = 10^{np.log10(m1):.1f} Msun...")
        ax.plot(
            a_f_values,
            np.abs(dp_da_grid[i_m]),
            linestyle,
            color='black',
            linewidth=linewidth,
            label=(f"$M_1 = 10^{{{np.log10(m1):.0f}}}$ $h^{{-1}} M_\\odot$ "
                f"($10^{{{np.log10(m1_in_mstar):.0f}}}$ $M_*$)"),
        )

    ax.set_xlabel(r"$a_F$ (scale factor at formation)", fontsize=12)
    ax.set_ylabel(r"$\frac{dP(a_F)}{da_F}$", fontsize=12)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.0, 3.5)
    ax.grid(True, alpha=0.3, which="both", linestyle="-", linewidth=0.5)
    ax.legend(fontsize=10, loc="upper right")

    fig.suptitle(
        "Differential Probability of Halo Formation: Press-Schechter Theory",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    output = Path(__file__).with_name("plot_halo_formation_times.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"\nSaved plot to {output}")
    
    # Also save as SVG for better quality
    output_svg = output.with_suffix(".svg")
    fig.savefig(output_svg, bbox_inches="tight")
    print(f"Saved plot to {output_svg}")

    plt.show()


if __name__ == "__main__":
    main()
