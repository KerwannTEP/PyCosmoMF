"""Reproduce the Lambda-CDM curves in Barkana & Loeb (2004), Figure 4.

The figure uses the Yoshida et al. (2003) cosmology, rather than the
Planck-2018-specific ``sigma_density`` fit. This example uses the package's
Eisenstein-Hu power spectrum and halo-mass-function classes. The power
spectrum is tabulated and interpolated because evaluating its integral at
every quadrature mass would be unnecessarily expensive.

The simulation volume is a comoving 1 Mpc box with zero mean overdensity.
The plotted curves are cosmic-mean Sheth-Tormen (ST01), extended
Press-Schechter, Barkana & Loeb (2004), and optionally extended
Sheth-Tormen (ST02).
"""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.constants import DELTA_C, YOSHIDA2003, Cosmology
from pycosmomf.crossing_laws import (
    BarkanaFunction,
    PressSchechterFunction,
    ShethTormenFunction,
)
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.halo_mass_functions import (
    BarkanaHaloMassFunction,
    PressSchechterHaloMassFunction,
    ShethTormenHaloMassFunction,
)
from pycosmomf.utils import M_to_R, R_to_M

INCLUDE_ST02 = True

# ----------------------------- Yoshida et al. LCDM ---------------------------
COSMO = YOSHIDA2003
POWER_SPECTRUM = EH98PowerSpectrum(COSMO)
RHO_M = COSMO.rho_m_0

L_BOX = 1.0  # Comoving Mpc
M_BOX = RHO_M * L_BOX**3
M_MIN = 7e5  # Msun


@dataclass(frozen=True)
class _InterpolatedPowerSpectrum:
    """Power-spectrum interface backed by an interpolation of ``sigma(R)``."""

    cosmology: Cosmology
    log_variance_spline: CubicSpline

    def sigma(self, R: float) -> float:
        """Return the RMS density fluctuation at comoving radius ``R``."""
        if R <= 0.0:
            raise ValueError("R must be positive.")

        mass = R_to_M(R, self.cosmology)
        return float(np.exp(0.5 * self.log_variance_spline(np.log(mass))))

    def dsigma_dR(self, R: float) -> float:
        """Return ``d sigma / dR`` in inverse comoving Mpc."""
        if R <= 0.0:
            raise ValueError("R must be positive.")

        mass = R_to_M(R, self.cosmology)
        log_mass = np.log(mass)
        sigma = self.sigma(R)
        dlogS_dlogM = self.log_variance_spline(log_mass, 1)

        return float(1.5 * sigma * dlogS_dlogM / R)


# Tabulate S(M) once: each unsampled EH98 sigma evaluation performs a
# 40,000-point integral.
_LOG_MASS = np.linspace(np.log(1e3), np.log(1e12), 400)
_LOG_VARIANCE = np.log(
    [
        POWER_SPECTRUM.sigma(M_to_R(np.exp(log_mass), COSMO)) ** 2
        for log_mass in _LOG_MASS
    ]
)
_LOG_VARIANCE_SPLINE = CubicSpline(_LOG_MASS, _LOG_VARIANCE)
POWER = _InterpolatedPowerSpectrum(COSMO, _LOG_VARIANCE_SPLINE)


def delta_c_at(z: float) -> float:
    """Return the collapse threshold extrapolated to redshift zero at ``z``."""
    return DELTA_C / float(COSMO.growth_factor(z))


def _box_count(mass_function, m_min: float, m_box: float) -> float:
    """Integrate a conditional halo mass function over the box's mass range."""

    def integrand(log_mass):
        mass = np.exp(log_mass)
        return (
            mass_function.dndM_conditional(mass, m_box, 0.0) * mass
        )

    count_density, _ = quad(
        integrand,
        np.log(m_min),
        np.log(m_box),
        limit=200,
    )
    return count_density * L_BOX**3


def _unconditional_box_count(
    mass_function: ShethTormenHaloMassFunction,
    m_min: float,
    m_box: float,
) -> float:
    """Integrate an unconditional halo mass function over the box's mass range."""

    def integrand(log_mass):
        mass = np.exp(log_mass)
        return mass_function.dndM_unconditional(mass) * mass

    count_density, _ = quad(
        integrand,
        np.log(m_min),
        np.log(m_box),
        limit=200,
    )
    return count_density * L_BOX**3


def curves(z_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the expected halo counts for each model over redshift."""
    results = {
        "cosmic mean (ST01)": [],
        "extended Press-Schechter": [],
        "hybrid (B&L 2004)": [],
    }
    if INCLUDE_ST02:
        results["extended ST (ST02)"] = []

    for z in z_grid:
        delta_c = delta_c_at(z)
        barkana = BarkanaFunction(delta_c=delta_c)
        crossing_st01 = ShethTormenFunction(
            barrier=ShethTormenBarrier(a=0.75, delta_c=delta_c),
            p=0.3,
        )

        results["cosmic mean (ST01)"].append(
            _unconditional_box_count(
                ShethTormenHaloMassFunction(
                    crossing=crossing_st01,
                    power=POWER,
                ),
                M_MIN,
                M_BOX,
            )
        )
        results["extended Press-Schechter"].append(
            _box_count(
                PressSchechterHaloMassFunction(
                    crossing=PressSchechterFunction(delta_c=delta_c),
                    power=POWER,
                ),
                M_MIN,
                M_BOX,
            )
        )
        results["hybrid (B&L 2004)"].append(
            _box_count(
                BarkanaHaloMassFunction(crossing=barkana, power=POWER),
                M_MIN,
                M_BOX,
            )
        )

        if INCLUDE_ST02:
            crossing_st02 = ShethTormenFunction(
                barrier=ShethTormenBarrier(delta_c=delta_c)
            )
            results["extended ST (ST02)"].append(
                _box_count(
                    ShethTormenHaloMassFunction(
                        crossing=crossing_st02,
                        power=POWER,
                    ),
                    M_MIN,
                    M_BOX,
                )
            )

    return {name: np.asarray(values) for name, values in results.items()}


# Digitized simulation points from Yoshida et al. (2003), Fig. 5, as shown
# in Barkana & Loeb (2004), Fig. 4.
LCDM_Z = np.array(
    [16.3, 17.1, 18.2, 19.2, 20.1, 21.1, 21.9, 22.9, 23.9, 25.1, 25.9, 26.8, 27.9, 29.0]
)
LCDM_N = np.array([330, 280, 210, 150, 110, 85, 62, 42, 24, 17, 11, 8, 8, 2])


if __name__ == "__main__":
    print(COSMO)
    print(
        f"sigma(M_min)={POWER.sigma(M_to_R(M_MIN, COSMO)):.2f}  "
        f"sigma(M_box)={POWER.sigma(M_to_R(M_BOX, COSMO)):.2f}  "
        f"M_box={M_BOX:.3g} Msun"
    )

    z_grid = np.linspace(14, 30, 33)
    counts = curves(z_grid)

    # Compare the hybrid model with the simulation values at their redshifts.
    hybrid_at_points = np.interp(
        LCDM_Z,
        z_grid,
        np.log(counts["hybrid (B&L 2004)"]),
    )
    print("   z    sim   hybrid  ratio")
    for z, simulation_count, model_count in zip(
        LCDM_Z,
        LCDM_N,
        np.exp(hybrid_at_points),
    ):
        print(
            f"{z:5.1f} {simulation_count:6.0f} {model_count:8.1f} "
            f"{model_count / simulation_count:6.2f}"
        )

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.semilogy(
        z_grid,
        counts["cosmic mean (ST01)"],
        "k:",
        label="cosmic mean (ST01)",
    )
    ax.semilogy(
        z_grid,
        counts["extended Press-Schechter"],
        "k--",
        label="extended Press-Schechter",
    )
    ax.semilogy(
        z_grid,
        counts["hybrid (B&L 2004)"],
        "k-",
        label="hybrid (B&L 2004)",
    )
    if INCLUDE_ST02:
        ax.semilogy(
            z_grid,
            counts["extended ST (ST02)"],
            "-.",
            color="tab:red",
            label="extended ST (ST02)",
        )
    ax.semilogy(
        LCDM_Z,
        LCDM_N,
        "ko",
        label=r"sim. $\Lambda$CDM (Yoshida)",
    )

    ax.set_xlim(14, 30)
    ax.set_ylim(0.5, 1e3)
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"N($>7\times10^5\,M_\odot$) [Mpc$^{-3}$]")
    ax.set_title(
        rf"$\Lambda$CDM: $n={COSMO.n_s:g}$, $\sigma_8={COSMO.sigma8:g}$, "
        rf"$\Omega_m={COSMO.omega_m:g}$, $h={COSMO.h:g}$",
        fontsize=9,
    )
    ax.legend(loc="lower left", fontsize=8)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig("fig4_lcdm.png", dpi=200)
    plt.show()
