"""Compare sigma(R) models for the Planck 2018 cosmology."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from pycosmomf.constants import PLANCK2018
from pycosmomf.density import (
    PLANCK2018_CAMB_SIGMA_FIT,
    CAMBPowerSpectrum,
    EH98PowerSpectrum,
)
from pycosmomf.utils import R_to_M


def ludlow_sigma_and_derivative(radii):
    """Evaluate the Ludlow et al. (2016) Eq. C.8 fit and d sigma / dR."""
    masses = np.array([R_to_M(float(R), PLANCK2018) for R in radii])
    x = 1e10 / PLANCK2018.h / masses
    denominator = 1.0 + 1.53 * x**0.275 + 3.36 * x**0.198
    sigma = 22.26 * x**0.292 / denominator
    denominator_slope = (
        1.53 * 0.275 * x**0.275
        + 3.36 * 0.198 * x**0.198
    ) / denominator
    derivative = -3.0 * sigma / radii * (0.292 - denominator_slope)
    return sigma, derivative


def main():
    """Plot sigma(R) and its radius derivative for the Planck cosmology."""
    radius_min = 5e-4
    radius_max = 1e4
    radii = np.logspace(np.log10(radius_min), np.log10(radius_max), 100)

    camb_data = np.loadtxt(Path(__file__).with_name("sigma_RMyr.txt"))
    camb_radii, camb_sigma = camb_data.T
    camb_derivative = np.gradient(camb_sigma, camb_radii)

    camb_power = CAMBPowerSpectrum(
        PLANCK2018,
        k_min=1e-6,
        k_max=1e4,
        n_k=10000,
    )
    camb_power_sigma = np.array([camb_power.sigma(R) for R in radii])
    camb_power_derivative = np.array([camb_power.dsigma_dR(R) for R in radii])

    eh98 = EH98PowerSpectrum(PLANCK2018)
    eh98_sigma = np.array([eh98.sigma(R) for R in radii])
    eh98_derivative = np.array([eh98.dsigma_dR(R) for R in radii])
    ludlow_sigma, ludlow_derivative = ludlow_sigma_and_derivative(radii)
    image_fit_sigma = np.array(
        [PLANCK2018_CAMB_SIGMA_FIT.sigma(R) for R in radii]
    )
    image_fit_derivative = np.array(
        [PLANCK2018_CAMB_SIGMA_FIT.dsigma_dR(R) for R in radii]
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9), sharex=True
    )
    sigma_log_ax, sigma_linear_ax = axes[0]
    derivative_symlog_ax, derivative_linear_ax = axes[1]

    eh98_color = "black"
    fit_color = "red"
    ludlow_color = "green"
    camb_color = "cyan"
    camb_power_color = "tab:blue"
    sigma8_radius = 8.0 / PLANCK2018.h

    for ax in (sigma_log_ax, sigma_linear_ax):
        ax.plot(
            radii,
            eh98_sigma,
            color=eh98_color,
            linewidth=2.2,
            label="Eisenstein & Hu (1998), no-wiggle",
            zorder=1,
        )
        ax.plot(
            camb_radii,
            camb_sigma,
            linestyle="none",
            marker="o",
            markersize=2.5,
            markerfacecolor=camb_color,
            markeredgecolor=camb_color,
            alpha=0.65,
            markevery=5,
            label="CAMB reference data",
            zorder=5,
        )
        ax.plot(
            radii,
            camb_power_sigma,
            color=camb_power_color,
            linewidth=2.0,
            label="CAMBPowerSpectrum (integrated P(k))",
            zorder=2,
        )
        ax.plot(
            radii,
            image_fit_sigma,
            color=fit_color,
            linewidth=2.0,
            linestyle="--",
            label="Supplied fit",
            zorder=3,
        )
        ax.plot(
            radii,
            ludlow_sigma,
            color=ludlow_color,
            linewidth=2.0,
            linestyle="-.",
            label="Ludlow et al. (2016), Eq. C.8",
            zorder=4,
        )
        ax.plot(
            sigma8_radius,
            PLANCK2018.sigma8,
            linestyle="none",
            marker="o",
            markersize=7.0,
            markerfacecolor="magenta",
            markeredgecolor="black",
            label=r"$\sigma_8$ at $R=8\,h^{-1}\,\mathrm{Mpc}$",
            zorder=10,
        )

    for ax in (derivative_symlog_ax, derivative_linear_ax):
        magnitude_plot = ax is derivative_symlog_ax
        transform = (lambda values: -values) if magnitude_plot else lambda values: values

        ax.plot(
            radii,
            transform(eh98_derivative),
            color=eh98_color,
            linewidth=2.2,
            label="Eisenstein & Hu (1998), no-wiggle",
            zorder=1,
        )
        ax.plot(
            camb_radii,
            transform(camb_derivative),
            linestyle="none",
            marker="o",
            markersize=2.5,
            markerfacecolor=camb_color,
            markeredgecolor=camb_color,
            alpha=0.65,
            markevery=5,
            label="CAMB reference data (numerical derivative)",
            zorder=5,
        )
        ax.plot(
            radii,
            transform(camb_power_derivative),
            color=camb_power_color,
            linewidth=2.0,
            label="CAMBPowerSpectrum (integrated derivative)",
            zorder=2,
        )
        ax.plot(
            radii,
            transform(image_fit_derivative),
            color=fit_color,
            linewidth=2.0,
            linestyle="--",
            label="Supplied fit (analytic derivative)",
            zorder=3,
        )
        ax.plot(
            radii,
            transform(ludlow_derivative),
            color=ludlow_color,
            linewidth=2.0,
            linestyle="-.",
            label="Ludlow et al. (2016), Eq. C.8",
            zorder=4,
        )

    sigma_log_ax.set_yscale("log")
    derivative_symlog_ax.set_yscale("log")
    derivative_symlog_ax.invert_yaxis()
    derivative_symlog_ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{-value:g}")
    )
    sigma_log_ax.set_title("Logarithmic y-axis")
    derivative_symlog_ax.set_title("Logarithmic y-axis (zero at top limit)")
    sigma_linear_ax.set_title("Linear y-axis")
    derivative_linear_ax.set_title("Linear y-axis")
    derivative_linear_ax.axhline(0.0, color="black", linewidth=0.8)

    sigma_log_ax.set_ylabel(r"$\sigma(R)$")
    sigma_linear_ax.set_ylabel(r"$\sigma(R)$")
    derivative_symlog_ax.set_ylabel(r"$d\sigma/dR$ [Mpc$^{-1}$]")
    derivative_linear_ax.set_ylabel(r"$d\sigma/dR$ [Mpc$^{-1}$]")
    derivative_symlog_ax.set_xlabel(r"Comoving smoothing radius $R$ [Mpc]")
    derivative_linear_ax.set_xlabel(r"Comoving smoothing radius $R$ [Mpc]")
    for ax in axes.flat:
        ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xlim(radius_min, radius_max)
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle(f"Density fluctuations for {PLANCK2018.name}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plt.show()


if __name__ == "__main__":
    main()
