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
A_F_MAX = 0.95
N_A_F = 50

# Parameters for numerical integration
MAXITER = 100  # Maximum number of iterations for numerical integration
EPSABS = 1e-3  # Absolute tolerance for numerical integration
EPSREL = 1e-3  # Relative tolerance for numerical integration
EPSA = 1e-2  # Relative step for the numerical derivative

# Line styles for different M1 values: dash-dotted, dashed, solid, dotted, dashed
LINE_STYLES = ['-.','--', '-', ':',  '--']
LINE_WIDTHS = [2.0, 4.0, 2.0, 2.0, 2.0]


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


def _compute_diff_prob_point(args: tuple) -> tuple[float, float, float]:
    """
    Compute differential probability for a given (a_f, M1) point.
    
    This is a module-level function to be pickle-able for multiprocessing.
    
    Parameters
    ----------
    args : tuple
        (a_f, M1) scale factor and mass pair
    
    Returns
    -------
    tuple[float, float, float]
        a_f, M1, and dP/da_F value.
    """
    a_f, m1 = args
    formation = PressSchechterHaloFormationTime()
    
    try:
        dp_da = formation.differential_probability_formation(
            a2=float(a_f),
            M1=m1,
            a1=A_FINAL,
            epsa=5e-2,  # Larger step for derivative (faster)
            epsabs=EPSABS,  # Very relaxed tolerance for speed
            epsrel=EPSREL,  # Very relaxed tolerance for speed
            maxiter=MAXITER,
        )
    except Exception as e:
        print(f"Warning: integration failed for a_f={a_f}, M1={m1:.2e}: {e}")
        dp_da = 0.0
    
    return a_f, m1, dp_da


def main() -> None:
    """Compute and plot dP(a_F)/da_F for multiple halo masses."""
    cosmology = _make_cosmology()
    print(f"Using cosmology: {cosmology.name}")
    print(f"Omega_m={cosmology.omega_m:.3f}, h={cosmology.h:.3f}, "
          f"sigma_8={cosmology.sigma8:.3f}")
    print(f"M1_VALUES in units of M*={M_STAR:.1e} Msun: {M1_VALUES_IN_M_STAR}")
    print()

    # Create scale factor grid
    a_f_values = np.linspace(A_F_MIN, A_F_MAX, N_A_F)

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    # Create all (a_f, M1) pairs for parallel evaluation
    print("Computing differential probabilities in parallel...")
    eval_pairs = []
    for m1 in M1_VALUES_MSUN:
        for a_f in a_f_values:
            eval_pairs.append((a_f, m1))

    # Use ProcessPoolExecutor to parallelize over all evaluation points
    with ProcessPoolExecutor(
        max_workers=os.cpu_count() or 1,
    ) as executor:
        results = list(executor.map(_compute_diff_prob_point, eval_pairs))

    # Reorganize results by mass
    results_by_mass = {m1: {} for m1 in M1_VALUES_MSUN}
    for a_f, m1, dp_da in results:
        results_by_mass[m1][a_f] = dp_da

    # Plot differential probability for each halo mass
    for m1, linestyle, linewidth, m1_label in zip(M1_VALUES_MSUN, LINE_STYLES, LINE_WIDTHS, M1_VALUES_IN_M_STAR):
        print(f"Plotting M1 = 10^{np.log10(m1):.1f} Msun...")
        
        # Extract dP/da_F values in the correct order
        dp_da_values = np.array([results_by_mass[m1][a_f] for a_f in a_f_values])
        
        # Plot the curve
        ax.plot(
            a_f_values,
            np.abs(dp_da_values),
            linestyle,
            color='black',
            linewidth=linewidth,
            label=f"$M_1 = 10^{{{np.log10(m1):.0f}}}$ $h^{{-1}} M_\\odot$ "
                  f"($10^{{{np.log10(m1_label):.0f}}}$ $M_*$)",
        )

    ax.set_xlabel(r"$a_F$ (scale factor at formation)", fontsize=12)
    ax.set_ylabel(r"$\frac{dP(a_F)}{da_F}$", fontsize=12)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.0, 3.5)
    ax.grid(True, alpha=0.3, which="both", linestyle='-', linewidth=0.5)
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
