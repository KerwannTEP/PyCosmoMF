"""Plot strong-consistency relative errors versus the initial variance S0."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.integrate import quad

from pycosmomf.barriers import (
    LinearBarrier,
    PressSchechterBarrier,
    SquareRootBarrier,
)
from pycosmomf.crossing_laws import (
    BarkanaFunction,
    LinearFunction,
    PressSchechterFunction,
    SquareRootFunction,
)

S_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0)
S0_MIN = 0.01
N_S0_VALUES = 50
GAUSSIAN_LIMIT = 8.0
S0_UPPER_MARGIN = 1e-4


def gaussian_average(crossing, barrier, S: float, S0: float) -> float:
    """Integrate the conditional crossing distribution over Gaussian delta0."""
    sigma0 = np.sqrt(S0)
    deltaS_sqrt = np.sqrt(S - S0)
    barrier_height = barrier(S0)
    u_min = (barrier_height - GAUSSIAN_LIMIT * sigma0) / deltaS_sqrt
    u_max = (barrier_height + GAUSSIAN_LIMIT * sigma0) / deltaS_sqrt

    def integrand(u: float) -> float:
        delta0 = barrier_height - deltaS_sqrt * u
        z = delta0 / sigma0
        conditional = crossing.f(S, S0, delta0)
        gaussian = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
        return conditional * gaussian * deltaS_sqrt / sigma0

    value, _ = quad(
        integrand,
        u_min,
        u_max,
        points=[0.0] if u_min < 0.0 < u_max else None,
        epsabs=1e-12,
        epsrel=1e-8,
        limit=300,
    )
    return value


def main() -> None:
    """Calculate and plot the relative error for several fixed S values."""
    linear_barrier = LinearBarrier()
    square_root_barrier = SquareRootBarrier()
    barkana = BarkanaFunction()
    models = (
        (
            "Press–Schechter",
            PressSchechterFunction(),
            PressSchechterBarrier(),
            lambda crossing, S: crossing.f_unconditional(S),
        ),
        (
            "Linear",
            LinearFunction(barrier=linear_barrier),
            linear_barrier,
            lambda crossing, S: crossing.f_unconditional(S),
        ),
        (
            "Square root",
            SquareRootFunction(barrier=square_root_barrier),
            square_root_barrier,
            lambda crossing, S: crossing.f_unconditional(S),
        ),
        (
            "Barkana–Loeb",
            barkana,
            PressSchechterBarrier(delta_c=barkana.delta_c),
            lambda crossing, S: crossing.f(S, 0.0, 0.0),
        ),
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    color_norm = LogNorm(vmin=S_VALUES[0], vmax=S_VALUES[-1])
    colormap = plt.colormaps["viridis"]

    for ax, (name, crossing, barrier, unconditional_at_S) in zip(
        axes.flat,
        models,
    ):
        for S in S_VALUES:
            S0_max = min(10.0, S) * (1.0 - S0_UPPER_MARGIN)
            S0_values = np.geomspace(S0_MIN, S0_max, N_S0_VALUES)
            unconditional = unconditional_at_S(crossing, S)
            relative_errors = [
                abs((gaussian_average(crossing, barrier, S, S0) - unconditional)
                    / unconditional)
                for S0 in S0_values
            ]

            ax.plot(
                S0_values,
                relative_errors,
                color=colormap(color_norm(S)),
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(r"$|\Delta f(S;S_0)|/f(S)$")
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.25)
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$S_0$")

    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=color_norm, cmap=colormap),
        ax=axes.ravel().tolist(),
        label=r"$S$",
    )
    colorbar.set_ticks(S_VALUES)
    colorbar.set_ticklabels([f"{S:g}" for S in S_VALUES])
    fig.suptitle(
        r"$\left|\int d\delta_0\,f(S\mid S_0,\delta_0)p(\delta_0)-f(S)\right|/f(S)$"
    )

    output = Path(__file__).with_name(
        "strong_consistency_relative_difference_vs_S0.png"
    )
    fig.savefig(output, dpi=160)
    print(f"Saved plot to {output}")
    plt.show()


if __name__ == "__main__":
    main()
