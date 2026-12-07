"""Compare PS, ST, and square-root halo formation-time distributions."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from pycosmomf.constants import Cosmology
from pycosmomf.density.density_fluctuations_eisentein1998 import EH98PowerSpectrum
from pycosmomf.halo_formation_times import (
    PressSchechterHaloFormationTime,
    ShethTormenHaloFormationTime,
    SquareRootHaloFormationTime,
)

H0 = 70.0
H_REDUCED = H0 / 100.0
OMEGA_M = 0.3
OMEGA_B = 0.022 / H_REDUCED**2
SIGMA8 = 0.93
N_S = 0.96
TCMB = 2.7255
M_STAR = 1.0e13 / H_REDUCED
M1_VALUES_IN_M_STAR = np.array([100.0, 10.0, 1.0, 0.1, 0.01])
M1_VALUES_MSUN = M1_VALUES_IN_M_STAR * M_STAR
A_FINAL = 1.0
A_F_MIN = 0.2
A_F_MAX = 0.97
N_A_F = 50
MAXITER = 100
EPSABS = 1e-3
EPSREL = 1e-3
EPSA = 1e-2
MODEL_NAMES = ("PS", "ST", "Square root")
MODEL_LINE_STYLES = ("-", "--", "-.")
_FORMATION_MODELS = None


def _make_cosmology() -> Cosmology:
    """Build the cosmology used by the source formation-time examples."""
    return Cosmology.from_omegas(
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        h=H_REDUCED,
        n_s=N_S,
        sigma8=SIGMA8,
        t_cmb=TCMB,
        name="Paper cosmology (Omega_m=0.3, h=0.7, sigma8=0.93)",
    )


def _init_worker() -> None:
    """Construct the three formation-time models once per worker."""
    global _FORMATION_MODELS
    power = EH98PowerSpectrum(cosmology=_make_cosmology())
    _FORMATION_MODELS = (
        PressSchechterHaloFormationTime(power=power),
        ShethTormenHaloFormationTime(power=power),
        SquareRootHaloFormationTime(power=power),
    )


def _compute_point(args: tuple[int, int, float, float]) -> tuple[int, int, tuple[float, ...]]:
    """Compute all model predictions for one mass and formation scale factor."""
    mass_index, scale_index, formation_scale, halo_mass = args
    results = []
    for model, name in zip(_FORMATION_MODELS, MODEL_NAMES):
        try:
            value = model.differential_probability_formation(
                a2=float(formation_scale),
                M1=float(halo_mass),
                a1=A_FINAL,
                epsa=EPSA,
                epsabs=EPSABS,
                epsrel=EPSREL,
                maxiter=MAXITER,
            )
        except Exception as error:
            print(
                f"Warning: {name} integration failed for "
                f"a_F={formation_scale:.3f}, M1={halo_mass:.2e}: {error}"
            )
            value = np.nan
        results.append(float(value))
    return mass_index, scale_index, tuple(results)


def main() -> None:
    """Calculate and plot all formation-time distributions together."""
    scale_factors = np.linspace(A_F_MIN, A_F_MAX, N_A_F)
    tasks = [
        (mass_index, scale_index, formation_scale, halo_mass)
        for mass_index, halo_mass in enumerate(M1_VALUES_MSUN)
        for scale_index, formation_scale in enumerate(scale_factors)
    ]
    predictions = np.full((len(MODEL_NAMES), len(M1_VALUES_MSUN), len(scale_factors)), np.nan)

    with ProcessPoolExecutor(
        max_workers=min(os.cpu_count() or 1, 8),
        initializer=_init_worker,
    ) as executor:
        for mass_index, scale_index, model_values in executor.map(
            _compute_point, tasks, chunksize=5
        ):
            predictions[:, mass_index, scale_index] = model_values

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axis = plt.subplots(figsize=(8, 6))
    for mass_index, (mass, mass_in_mstar) in enumerate(
        zip(M1_VALUES_MSUN, M1_VALUES_IN_M_STAR)
    ):
        color = colors[mass_index % len(colors)]
        mass_label = (
            rf"$M_1=10^{{{np.log10(mass):.0f}}}$ $h^{{-1}}M_\odot$ "
            rf"($10^{{{np.log10(mass_in_mstar):.0f}}}M_\star$)"
        )
        for model_index, line_style in enumerate(MODEL_LINE_STYLES):
            axis.plot(
                scale_factors,
                np.abs(predictions[model_index, mass_index]),
                color=color,
                linestyle=line_style,
                linewidth=2.0,
                label=mass_label if model_index == 0 else "_nolegend_",
            )

    mass_handles = [
        Line2D(
            [], [], color=colors[index % len(colors)], linestyle="-",
            label=(
                rf"$10^{{{np.log10(mass):.0f}}}$ $h^{{-1}}M_\odot$ "
                rf"($10^{{{np.log10(mass_in_mstar):.0f}}}M_\star$)"
            ),
        )
        for index, (mass, mass_in_mstar) in enumerate(
            zip(M1_VALUES_MSUN, M1_VALUES_IN_M_STAR)
        )
    ]
    model_handles = [
        Line2D([], [], color="black", linestyle=style, label=name)
        for name, style in zip(MODEL_NAMES, MODEL_LINE_STYLES)
    ]

    axis.set_xlabel(r"$a_F$ (scale factor at formation)", fontsize=12)
    axis.set_ylabel(r"$\frac{dP(a_F)}{da_F}$", fontsize=12)
    axis.set_xlim(0.2, 1.0)
    axis.set_ylim(0.0, 3.5)
    axis.grid(True, alpha=0.3, which="both", linestyle="-", linewidth=0.5)
    axis.legend(handles=mass_handles, title=r"$M_1$", fontsize=8, loc="upper right")
    fig.legend(
        handles=model_handles,
        title="Model / line style",
        loc="lower center",
        ncol=len(model_handles),
    )
    fig.suptitle("Halo formation-time distributions", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.96))

    output = Path(__file__).with_name("plot_halo_formation_times.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Saved plots to {output} and {output.with_suffix('.svg')}")
    plt.show()


if __name__ == "__main__":
    main()
