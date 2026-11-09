"""Compare sigma(R) models for the Planck 2018 cosmology."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pycosmomf.constants import PLANCK2018
from pycosmomf.density import EH98PowerSpectrum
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

    eh98 = EH98PowerSpectrum(PLANCK2018)
    eh98_sigma = np.array([eh98.sigma(R) for R in radii])
    eh98_derivative = np.array([eh98.dsigma_dR(R) for R in radii])
    ludlow_sigma, ludlow_derivative = ludlow_sigma_and_derivative(radii)

    fig, (sigma_ax, derivative_ax) = plt.subplots(
        2, 1, figsize=(8, 8), sharex=True
    )
    sigma_ax.loglog(
        radii,
        eh98_sigma,
        "--",
        label="Eisenstein & Hu (1998), no-wiggle",
    )
    sigma_ax.loglog(
        camb_radii,
        camb_sigma,
        ":",
        label="CAMB calculation",
    )
    sigma_ax.loglog(
        radii,
        ludlow_sigma,
        "-.",
        label="Ludlow et al. (2016), Eq. C.8",
    )
    derivative_ax.semilogx(
        radii,
        eh98_derivative,
        "--",
        label="Eisenstein & Hu (1998), no-wiggle",
    )
    derivative_ax.semilogx(
        camb_radii,
        camb_derivative,
        ":",
        label="CAMB calculation (numerical derivative)",
    )
    derivative_ax.semilogx(
        radii,
        ludlow_derivative,
        "-.",
        label="Ludlow et al. (2016), Eq. C.8",
    )

    sigma_ax.set_ylabel(r"$\sigma(R)$")
    sigma_ax.set_title(f"Density fluctuations for {PLANCK2018.name}")
    sigma_ax.legend()
    derivative_ax.set_yscale("symlog", linthresh=1e-6)
    derivative_ax.axhline(0.0, color="black", linewidth=0.8)
    derivative_ax.set_xlabel(r"Comoving smoothing radius $R$ [Mpc]")
    derivative_ax.set_ylabel(r"$d\sigma/dR$ [Mpc$^{-1}$]")
    derivative_ax.legend()

    for ax in (sigma_ax, derivative_ax):
        ax.set_xlim(radius_min, radius_max)
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
