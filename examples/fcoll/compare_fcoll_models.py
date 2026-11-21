"""Compare conditional collapsed fractions as a function of redshift."""

from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from pycosmomf.barriers import ShethTormenBarrier, SquareRootBarrier
from pycosmomf.constants import YOSHIDA2003
from pycosmomf.crossing_laws import (
    BarkanaFunction,
    PressSchechterFunction,
    ShethTormenFunction,
    SquareRootFunction,
)
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.utils import M_to_R, solve_volterra

COSMO = YOSHIDA2003
POWER_SPECTRUM = EH98PowerSpectrum(COSMO)
L_BOX = 1.0
M_BOX = COSMO.rho_m_0 * L_BOX**3
M_min = 7.0e5
delta_L = 0.0

zmin, zmax, nbz = 14.0, 30.0, 33
nbS = 1000
max_workers = None

listz = np.linspace(zmin, zmax, nbz)
R0 = M_to_R(M_BOX, COSMO)
R_min = M_to_R(M_min, COSMO)

barrier_ST = ShethTormenBarrier()
crossing_ST = ShethTormenFunction(cosmology=COSMO)
crossing_PS = PressSchechterFunction(cosmology=COSMO)
barrier_SQR = SquareRootBarrier()
crossing_SQR = SquareRootFunction(cosmology=COSMO)
crossing_B04 = BarkanaFunction()

models = (
    ("PS74", "black", "-", "PS74"),
    ("ST02_V", "blue", "--", "ST02 (Volterra)"),
    ("ST02_approx", "red", "-", "ST02 (approximation)"),
    ("SQR_V", "magenta", "--", "Square-root (Volterra)"),
    ("B04", "green", "-", "Barkana & Loeb (2004)"),
)


def _volterra_fcoll(S, S0, barrier):
    return solve_volterra(S, S0, delta_L, barrier, nbS)[2][-1]


def compute_all_fcoll(z):
    """Compute all conditional collapsed fractions at redshift z."""
    S0 = POWER_SPECTRUM.sigma(R0, z) ** 2
    S = POWER_SPECTRUM.sigma(R_min, z) ** 2

    if S <= S0:
        return (0.0,) * len(models)

    return (
        crossing_PS.fcoll(S, S0, delta_L),
        _volterra_fcoll(S, S0, barrier_ST),
        crossing_ST.fcoll(S, S0, delta_L),
        _volterra_fcoll(S, S0, barrier_SQR),
        crossing_B04.fcoll(S, S0, delta_L),
    )


def main():
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = np.asarray(list(executor.map(compute_all_fcoll, listz)))

    miny = max(float(np.min(results)), 1e-12)
    maxy = min(max(float(np.max(results)), 1.0), 10.0)

    fig, ax = plt.subplots(figsize=(9, 6))
    for values, (_, color, linestyle, label) in zip(results.T, models):
        ax.plot(listz, values + 1e-12, color=color, linestyle=linestyle, label=label)

    ax.set(
        xlim=(zmin, zmax),
        ylim=(miny, maxy),
        xlabel=r"$z$",
        ylabel=r"$f_{\mathrm{coll}}$",
        title=(
            rf"$M_\min={M_min:.1e}\,M_\odot,"
            rf"\quad L_\mathrm{{box}}={L_BOX:.1f}\,\mathrm{{cMpc}},"
            rf"\quad \delta_L={delta_L:.1f}$"
        ),
    )
    ax.set_yscale("log")
    ax.legend(loc="lower left", fontsize=9)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
