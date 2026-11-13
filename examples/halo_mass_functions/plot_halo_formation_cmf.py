"""Plot the conditional mass function dN/d(ln(M2/M1)) using Press-Schechter theory.

This script computes dN/d(ln(M2/M1)) = M2 * dN/dM2(M2,z2|M1,z1) for the
Press-Schechter case, using parameters from Section VII.A and Figure 6 of
https://arxiv.org/pdf/astro-ph/0611454 (Excursion Set Theory).

The computation tracks how progenitor halos of mass M2 at redshift z2 partition
a parent halo of mass M1 at redshift z1 (earlier time).
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize

from pycosmomf.constants import Cosmology
from pycosmomf.crossing_laws import PressSchechterFunction
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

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

# Parent halo masses in units of M*
M1_VALUES_IN_M_STAR = np.array([100.0, 10.0, 1.0, 0.1])
M1_VALUES_MSUN = M1_VALUES_IN_M_STAR * M_STAR

# Redshifts for progenitors (z1=0 is the parent halo)
Z1 = 0.0
Z2_VALUES = np.array([0.25, 0.5, 1.0, 3.0])

# Mass grid for M2 (progenitor masses)
MASS_MIN_MSUN = 1.0e8
N_MASS = 400

# Power spectrum parameters
K_MIN_MPC_INV = 1.0e-4
K_MAX_MPC_INV = 1.0e4
N_K = 500


def _make_cosmology() -> Cosmology:
    """Build the cosmology from Section VII.A of the paper."""
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H_REDUCED,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Paper cosmology (Omega_m=0.3, h=0.7, sigma8=0.93)",
    )


def _make_power_spectrum() -> EH98PowerSpectrum:
    """Create EH98 power spectrum with paper parameters."""
    return EH98PowerSpectrum(
        cosmology=_make_cosmology(),
        lnk_min=float(np.log(K_MIN_MPC_INV)),
        lnk_max=float(np.log(K_MAX_MPC_INV)),
        n_k=N_K,
    )


def _compute_cmf_worker(m1: float, z2: float) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute dN/d(ln(M2/M1)) for a given M1 and z2.
    
    This is a module-level function to be pickle-able for multiprocessing.
    
    Returns
    -------
    tuple[float, np.ndarray, np.ndarray]
        M1 value, M2_values (physical masses in Msun), and dN_dln_M2_over_M1 (dimensionless).
    """
    # Create fresh power spectrum for this worker
    power = _make_power_spectrum()

    # Maximum M2 is the parent mass M1
    mass_max_msun = m1 * 0.99  # Just below M1
    
    # Create mass grid
    masses_msun = np.geomspace(MASS_MIN_MSUN, mass_max_msun, N_MASS)

    # Create HMF instance
    hmf = PressSchechterHaloMassFunction(
        crossing=PressSchechterFunction(),
        power=power,
    )

    # Compute dN/dM2 using dNdM_progenitors for all masses and z2
    dNdM2_values = np.array(
        [
            hmf.dNdM_progenitors(
                M2=float(mass),
                z2=z2,
                M1=m1,
                z1=Z1,
            )
            for mass in masses_msun
        ]
    )

    # Convert to dN/d(ln(M2)) = M2 * dN/dM2
    dN_dlnM2 = masses_msun * dNdM2_values

    # Compute d(ln(M2/M1)) = d(ln(M2)) - d(ln(M1))
    # Since M1 is constant, dN/d(ln(M2/M1)) = dN/d(ln(M2))
    dN_dln_M2_over_M1 = dN_dlnM2

    return m1, masses_msun, dN_dln_M2_over_M1


def main() -> None:
    """Compute and plot dN/d(ln(M2/M1)) for multiple M1 and z2 values."""
    cosmology = _make_cosmology()
    print(f"Using cosmology: {cosmology.name}")
    print(f"Omega_m={cosmology.omega_m:.3f}, h={cosmology.h:.3f}, "
          f"sigma_8={cosmology.sigma8:.3f}")
    print(f"Z1={Z1}, Z2_VALUES={Z2_VALUES}")
    print(f"M1_VALUES in units of M*={M_STAR:.1e} Msun: {M1_VALUES_IN_M_STAR}")
    print()

    # Create 2x2 subplot layout for the 4 z2 values
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat = axes.flatten()

    # Line styles for different M1 values: solid, dashed, dotted, dash-dotted
    line_styles = ['-', '--', ':', '-.']
    colors = ['black', 'black', 'black', 'black']

    # Compute CMF for all combinations of M1 and z2
    for idx, z2 in enumerate(Z2_VALUES):
        ax = axes_flat[idx]
        
        # Use ProcessPoolExecutor to parallelize over M1 values
        with ProcessPoolExecutor(
            max_workers=min(len(M1_VALUES_MSUN), os.cpu_count() or 1),
        ) as executor:
            # Submit all jobs for this z2
            futures = {
                executor.submit(_compute_cmf_worker, m1, z2): m1
                for m1 in M1_VALUES_MSUN
            }
            
            # Collect results as they complete
            results = []
            for future in futures:
                m1, masses_msun, dN_dln_M2_over_M1 = future.result()
                results.append((m1, masses_msun, dN_dln_M2_over_M1))

        # Plot each M1 curve
        for (m1, masses_msun, dN_dln_M2_over_M1), linestyle, color, m1_label in zip(
            results, line_styles, colors, M1_VALUES_IN_M_STAR
        ):
            mass_ratio = masses_msun / m1
            ax.loglog(
                mass_ratio,
                np.abs(dN_dln_M2_over_M1),
                linestyle,
                color=color,
                linewidth=2.0,
                label=f"$M_1 = 10^{{{np.log10(m1):.0f}}}$ $h^{{-1}} M_\\odot = 10^{{{np.log10(m1_label):.0f}}}$ $M_*$",
            )

        ax.set_xlabel(r"$M_2/M_1$", fontsize=11)
        ax.set_ylabel(r"$\frac{dN(M_2)dM_2}{d\ln(M_2/M_1)}$", fontsize=11)
        ax.set_title(f"$z_2 = {z2}$", fontsize=12)
        ax.grid(True, alpha=0.3, which="both", linestyle='-', linewidth=0.5)
        ax.set_xlim(1e-3, 1.0)
        ax.set_ylim(0.01, 1e2)
        
        # Add legend only to the bottom-left subplot
        if idx == 2:
            ax.legend(fontsize=9, loc="upper right")

    fig.suptitle(
        "Conditional Mass Function: Press-Schechter Theory",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()

    output = Path(__file__).with_name("plot_halo_formation_cmf.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {output}")
    
    # Also save as SVG for better quality
    output_svg = output.with_suffix(".svg")
    fig.savefig(output_svg, bbox_inches="tight")
    print(f"Saved plot to {output_svg}")

    plt.show()


if __name__ == "__main__":
    main()
