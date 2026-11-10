"""Check the ST Volterra solution's strong-consistency condition."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from numpy.polynomial.hermite import hermgauss

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.utils import solve_volterra

S_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0)
S0_MIN = 0.01
N_S0_VALUES = 21
S0_UPPER_MARGIN = 0.3
N_GAUSS_NODES = 32
N_VOLTERRA_POINTS = 100


@lru_cache(maxsize=1)
def gaussian_quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Return the Gauss-Hermite nodes and weights used for Gaussian averaging."""
    return hermgauss(N_GAUSS_NODES)


def volterra_at_S(
    S: float,
    S0: float,
    delta0: float,
    barrier: ShethTormenBarrier,
) -> float:
    """Return the Volterra first-crossing distribution at its final grid point."""
    _, first_crossing, _ = solve_volterra(
        S=S,
        S0=S0,
        delta0=delta0,
        barrier=barrier,
        nbS=N_VOLTERRA_POINTS,
    )
    return float(first_crossing[-1])


def gaussian_average_volterra(
    S: float,
    S0: float,
    barrier: ShethTormenBarrier,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Average constrained Volterra solutions over the Gaussian delta0."""
    delta0_values = np.sqrt(2.0 * S0) * nodes
    conditional_values = (
        volterra_at_S(S, S0, float(delta0), barrier)
        for delta0 in delta0_values
    )
    return float(
        np.dot(weights, np.fromiter(conditional_values, dtype=float))
        / np.sqrt(np.pi)
    )


def relative_error_at_s0(arguments: tuple[float, float, float]) -> float:
    """Compute one strong-consistency error for a given ``(S, S0)`` pair."""
    S, S0, unconditional = arguments
    barrier = ShethTormenBarrier()
    nodes, weights = gaussian_quadrature()
    constrained = gaussian_average_volterra(
        S,
        S0,
        barrier,
        nodes,
        weights,
    )
    return abs((constrained - unconditional) / unconditional)


def main() -> None:
    """Plot the relative difference versus S0 for several final variances."""
    barrier = ShethTormenBarrier()
    S0_barrier = barrier(0.0) ** 2

    fig, axes = plt.subplots(
        1,
        1,
        figsize=(8, 5.5),
        constrained_layout=True,
    )
    color_norm = LogNorm(vmin=S_VALUES[0], vmax=S_VALUES[-1])
    colormap = plt.colormaps["viridis"]

    with ProcessPoolExecutor() as executor:
        for S in S_VALUES:
            S0_max = min(10.0, S) * (1.0 - S0_UPPER_MARGIN)
            S0_values = np.geomspace(S0_MIN, S0_max, N_S0_VALUES)
            unconditional = volterra_at_S(S, 0.0, 0.0, barrier)
            tasks = [
                (S, S0, unconditional)
                for S0 in S0_values
            ]
            relative_errors = list(
                executor.map(relative_error_at_s0, tasks)
            )
            axes.plot(
                S0_values,
                relative_errors,
                color=colormap(color_norm(S)),
                label=rf"$S={S:g}$",
            )

    axes.axvline(
        S0_barrier,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=r"$S_0=B(0)^2$",
    )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel(r"$S_0$")
    axes.set_ylabel(r"$|\int d\delta_0\,f_{\rm V}(S\mid S_0,\delta_0)p(\delta_0)-f_{\rm V}(S)|/f_{\rm V}(S)$")
    axes.set_title("Sheth–Tormen barrier: Volterra strong consistency")
    axes.grid(True, which="both", alpha=0.25)
    axes.minorticks_on()
    axes.tick_params(which="both", direction="in", top=True, right=True)

    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=color_norm, cmap=colormap),
        ax=axes,
        label=r"$S$",
    )
    colorbar.set_ticks(S_VALUES)
    colorbar.set_ticklabels([f"{S:g}" for S in S_VALUES])
    axes.legend(loc="best")

    output = Path(__file__).with_name(
        "strong_consistency_st_volterra.png"
    )
    fig.savefig(output, dpi=160)
    print(f"Saved plot to {output}")
    plt.show()


if __name__ == "__main__":
    main()
