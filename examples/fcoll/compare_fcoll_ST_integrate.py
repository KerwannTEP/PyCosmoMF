"""Compute conditional collapsed fractions on a (delta_NL, S0, S) grid."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.integrate import quad

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.crossing_laws import (
    ShethTormenFunction,
)
from pycosmomf.utils import deltaNL_to_deltaL, solve_volterra

# Grid boundaries (inclusive)
SIGMA_MIN, SIGMA_MAX, NB_S = 0.01, 15.0, 50  # sigma, with S = sigma**2
SIGMA0_MIN, SIGMA0_MAX, NB_S0 = 0.01, 15.0, 50  # sigma0, with S0 = sigma0**2
DELTA_NL_MIN, DELTA_NL_MAX, NB_DELTA = -0.99, 20.0, 50  # log spacing, so > 0

max_workers = None
output_file = "fcoll_grid.npz"

list_sigma = np.linspace(SIGMA_MIN, SIGMA_MAX, NB_S)
list_sigma0 = np.linspace(SIGMA0_MIN, SIGMA0_MAX, NB_S0)
list_S = list_sigma**2
list_S0 = list_sigma0**2
list_delta_NL = np.geomspace(1 + DELTA_NL_MIN, 1 + DELTA_NL_MAX, NB_DELTA) - 1

barrier_ST = ShethTormenBarrier()
crossing_ST = ShethTormenFunction()

def fcoll_ST_integrate(
    S: float,
    S0: float,
    delta0: float,
    epsabs: float = 1e-5,
    epsrel: float = 1e-5,
) -> float:

    if S <= S0:
        return 0.0

    result, _error = quad(
        lambda Sp: crossing_ST.f(Sp, S0, delta0),
        S0,
        S,
        epsabs=epsabs,
        epsrel=epsrel,
    )

    return float(np.clip(result, 0.0, 1.0))


def compute_fcoll(params):
    """Return (integrated, approximate) f_coll, or NaNs if S <= S0."""
    delta_NL, S0, S = params

    if S <= S0:
        return np.nan, np.nan

    delta_L = deltaNL_to_deltaL(delta_NL)
    intg = fcoll_ST_integrate(S, S0, delta_L)
    approx = crossing_ST.fcoll(S, S0, delta_L)
    return intg, approx


def compute_grid():
    """Return two arrays of shape (NB_DELTA, NB_S0, NB_S)."""
    params = product(list_delta_NL, list_S0, list_S)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = np.asarray(
            list(executor.map(compute_fcoll, params, chunksize=20)),
            dtype=float,
        )

    shape = (NB_DELTA, NB_S0, NB_S)
    return results[:, 0].reshape(shape), results[:, 1].reshape(shape)


def plot_parity(intg, approx):
    delta_grid = np.broadcast_to(list_delta_NL[:, None, None], intg.shape)

    # NaNs (S <= S0) and non-positive values fail these tests
    mask = (intg > 0) & (approx > 0) & np.isfinite(intg) & np.isfinite(approx)
    if not mask.any():
        raise RuntimeError("No positive, finite f_coll pairs to plot.")

    x, y = intg[mask], approx[mask]
    lims = (0.0, 1.0)
    
    print("x (integrated)    y (approx)")
    for xi, yi in zip(x, y):
        print(f"{xi:.6e}    {yi:.6e}")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(lims, lims, "k--", linewidth=1, label="1:1")
    points = ax.scatter(x, y, c=delta_grid[mask], norm=LogNorm(), s=8, zorder=3)
    fig.colorbar(points, ax=ax, label=r"$\delta_{\mathrm{NL}}$")

    ax.set(
        xlim=lims,
        ylim=lims,
        xlabel=r"$f_{\mathrm{coll}}$ (ST02, integrated)",
        ylabel=r"$f_{\mathrm{coll}}$ (ST02, approximation)",
    )
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()




def plot_difference_histogram(intg, approx, nbins=100):
    """Plot the distribution of differences between the two f_coll estimates."""

    mask = (
        (intg > 0)
        & (approx > 0)
        & np.isfinite(intg + approx)
    )

    diff = approx[mask] - intg[mask]

    mean = np.mean(diff)
    std = np.std(diff)
    max = np.max(np.abs(diff))
    p01, p99, p9999 = np.percentile(diff, [1, 99, 99.99])
    p99_abs = np.percentile(np.abs(diff), 99)
    p9999_abs = np.percentile(np.abs(diff), 99.99)

    print("\nDifference statistics (approx - integrated):")
    print(f"Number of points : {diff.size}")
    print(f"Mean             : {mean:.6e}")
    print(f"Standard deviation: {std:.6e}")
    print(f"Maximum abs       : {max:.6e}")
    print(f"1st percentile   : {p01:.6e}")
    print(f"99th percentile  : {p99:.6e}")
    print(f"99.99th percentile  : {p9999:.6e}")
    print(f"99th percentile |diff| : {p99_abs:.6e}")
    print(f"99.99th percentile |diff| : {p9999_abs:.6e}")
    
    # Find the 10 largest absolute errors
    indices = np.argwhere(mask)
    order = np.argsort(np.abs(diff))[::-1]

    print("\nLargest absolute errors:")
    print("delta_NL       S0             S              difference")

    for i in order[:10]:
        idx = tuple(indices[i])
        delta_NL = list_delta_NL[idx[0]]
        S0 = list_S0[idx[1]]
        S = list_S[idx[2]]

        print(
            f"{delta_NL:12.5e} "
            f"{S0:12.5e} "
            f"{S:12.5e} "
            f"{diff[i]:12.5e}"
        )

    # Display central 99% of the distribution
    xmin, xmax = np.percentile(diff, [0.5, 99.5])

    # Rescale differences for readability
    scale = 1e4
    diff_plot = diff * scale

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.hist(
        diff_plot,
        bins=nbins,
        range=(xmin * scale, xmax * scale),
        weights=np.ones(diff.size) / diff.size,
        color="steelblue",
        edgecolor="white",
        linewidth=0.5,
        alpha=0.85,
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.6,
        label="Zero",
    )

    ax.axvline(
        mean * scale,
        color="crimson",
        linewidth=1.8,
        label=fr"Mean = {mean:.3e}",
    )

    ax.set(
        xlabel=(
            r"$f_{\rm coll}^{\rm approx}"
            r"-f_{\rm coll}^{\rm integrated}"
            r"\quad [10^{-4}]$"
        ),
        ylabel="Fraction of grid points per bin",
        title=r"Distribution of $f_{\rm coll}$ differences",
    )

    ax.grid(axis="y", alpha=0.3)
    ax.grid(axis="x", visible=False)

    ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    plt.show()

    

def main():
    volterra, approx = compute_grid()

    plot_parity(volterra, approx)
    plot_difference_histogram(volterra, approx)


if __name__ == "__main__":
    main()