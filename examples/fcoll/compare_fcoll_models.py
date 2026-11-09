"""Compare conditional collapsed fractions as a function of redshift."""

from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from pycosmomf.barriers import (
    ShethTormenBarrier,
    SquareRootBarrier,
)
from pycosmomf.constants import YOSHIDA2003
from pycosmomf.crossing_laws import (
    BarkanaFunction,
    PressSchechterFunction,
    ShethTormenFunction,
    SquareRootFunction,
)
from pycosmomf.density import EH98PowerSpectrum, growth_factor
from pycosmomf.utils import M_to_R, solve_volterra

# ============================================================
# Parameters
# ============================================================

COSMO = YOSHIDA2003
POWER_SPECTRUM = EH98PowerSpectrum(COSMO)
L_BOX = 1.0          # Comoving box length [Mpc]
M_BOX = COSMO.rho_m_0 * L_BOX**3
M_min = 7.0e5        # Minimum halo mass [Msun]
delta_L = 0.0         # Zero mean overdensity in the box

zmin = 14.0
zmax = 30.0
nbz = 33
nbS = 1000

max_workers = None  # None uses the available CPU cores.

listz = np.linspace(zmin, zmax, nbz)
R0 = M_to_R(M_BOX, COSMO)


# ============================================================
# Initial conditions
# ============================================================

# Convert minimum halo mass to comoving smoothing radius.
# M_to_R uses the total matter density.
R_min = M_to_R(M_min, COSMO)

# Variance at z = 0.
S_min = POWER_SPECTRUM.sigma(R_min)**2
S0 = POWER_SPECTRUM.sigma(R0)**2


# ============================================================
# First-crossing models
# ============================================================

# Sheth-Tormen barrier and collapsed-fraction approximation.
barrier_ST = ShethTormenBarrier()
crossing_ST = ShethTormenFunction()

# Press-Schechter crossing model.
crossing_PS = PressSchechterFunction()

# Square-root barrier and crossing model.
barrier_SQR = SquareRootBarrier()
crossing_SQR = SquareRootFunction()

# Barkana & Loeb model.
crossing_B04 = BarkanaFunction()


# ============================================================
# Compute all collapsed fractions at a given redshift
# ============================================================

def compute_all_fcoll(z):
    """Compute all conditional collapsed fractions at redshift z."""

    Dz = growth_factor(z, COSMO)

    S0_z = S0 * Dz**2
    S_z = S_min * Dz**2

    if S_z <= S0_z:
        return (0.0,) * 5

    # --------------------------------------------------------
    # Press-Schechter 1974
    # --------------------------------------------------------

    fcoll_PS74 = crossing_PS.fcoll(
        S_z, S0_z, delta_L
    )

    # --------------------------------------------------------
    # Sheth-Tormen 2002
    # --------------------------------------------------------

    # Volterra solution.
    _, _, listF_ST = solve_volterra(
        S=S_z,
        S0=S0_z,
        delta0=delta_L,
        barrier=barrier_ST,
        nbS=nbS,
    )

    fcoll_ST02_V = listF_ST[-1]

    # Secant-barrier approximation with a curvature correction.
    fcoll_ST02 = crossing_ST.fcoll(
        S_z, S0_z, delta_L
    )

    # --------------------------------------------------------
    # Square-root barrier
    # --------------------------------------------------------

    _, _, listF_SQR = solve_volterra(
        S=S_z,
        S0=S0_z,
        delta0=delta_L,
        barrier=barrier_SQR,
        nbS=nbS,
    )

    fcoll_SQR_V = listF_SQR[-1]

    # --------------------------------------------------------
    # Barkana & Loeb 2004
    # --------------------------------------------------------

    fcoll_B04 = crossing_B04.fcoll(
        S_z, S0_z, delta_L
    )

    return (
        fcoll_PS74,
        fcoll_ST02_V,
        fcoll_ST02,
        fcoll_SQR_V,
        fcoll_B04,
    )


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Compute redshift evolution in parallel
    # --------------------------------------------------------

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        values = list(executor.map(compute_all_fcoll, listz))

    results_array = np.asarray(values)

    models = [
        "PS74",
        "ST02_V",
        "ST02_approx",
        "SQR_V",
        "B04",
    ]

    results = {
        name: results_array[:, i]
        for i, name in enumerate(models)
    }

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    # Minimum y-value.
    miny = max(
        np.min(
            np.concatenate([
                results["PS74"],
                results["ST02_V"],
                results["ST02_approx"],
                results["SQR_V"],
                results["B04"],
            ])
        ),
        1e-12,
    )
    
    # Maximum y-value.
    maxy = min(
        max(
            np.max(
                np.concatenate([
                    results["PS74"],
                    results["ST02_V"],
                    results["ST02_approx"],
                    results["SQR_V"],
                    results["B04"],
                ])
            ),
            1.0,
        ),
        10.0,
    )
    
    # Avoid log(0).
    epsilon = 1e-12

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        listz,
        results["PS74"] + epsilon,
        color="black",
        label="PS74",
    )

    ax.plot(
        listz,
        results["ST02_V"] + epsilon,
        color="blue",
        linestyle="--",
        label="ST02 (Volterra)",
    )

    ax.plot(
        listz,
        results["ST02_approx"] + epsilon,
        color="red",
        label="ST02 (approximation)",
    )

    ax.plot(
        listz,
        results["SQR_V"] + epsilon,
        color="magenta",
        linestyle="--",
        label="Square-root (Volterra)",
    )

    ax.plot(
        listz,
        results["B04"] + epsilon,
        color="green",
        label="Barkana & Loeb (2004)",
    )

    # Axis formatting.
    ax.set_yscale("log")

    # Automatic bounds.
    ax.set_xlim(zmin, zmax)
    ax.set_ylim(miny, maxy)

    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$f_{\mathrm{coll}}$")

    ax.set_title(
        rf"$M_\min={M_min:.1e}\,M_\odot,"
        rf"\quad L_\mathrm{{box}}={L_BOX:.1f}\,\mathrm{{cMpc}},"
        rf"\quad \delta_L={delta_L:.1f}$"
    )

    ax.legend(loc="lower left", fontsize=9)

    ax.minorticks_on()
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
    )

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()