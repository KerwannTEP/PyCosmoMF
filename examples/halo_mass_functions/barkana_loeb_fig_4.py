"""Plot the Lambda-CDM and RSI predictions together as Barkana & Loeb Fig. 4.

The RSI parameters follow Yoshida et al. (2003): n_s(k0)=0.93,
dn_s/dln(k)=-0.03, k0=0.05 Mpc^-1, and sigma8=0.9. Both spectra use the
package's Eisenstein-Hu no-wiggle transfer function.

The simulation volume is a comoving 1 Mpc box with zero mean overdensity.
Each model and simulation marker appears only once in the legend.
"""
import os
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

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
from pycosmomf.utils import M_to_R, R_to_M, solve_volterra

INCLUDE_ST02 = True
VOLTERRA_NBS = 500
L_BOX = 1.0  # Comoving Mpc
M_MIN = 7e5  # Msun

LCDM_COSMOLOGY = YOSHIDA2003
RSI_COSMOLOGY = replace(YOSHIDA2003, n_s=0.93, name="Yoshida2003 RSI")
LCDM_Z = np.array(
    [16.3, 17.1, 18.2, 19.2, 20.1, 21.1, 21.9, 22.9, 23.9, 25.1, 25.9, 26.8, 27.9, 29.0]
)
LCDM_N = np.array([330, 280, 210, 150, 110, 85, 62, 42, 24, 17, 11, 8, 8, 2])
RSI_Z = np.array([16.3, 17.1, 18.2, 19.2, 20.1, 21.1])
RSI_N = np.array([23, 15, 8, 5, 2, 1])


@dataclass(frozen=True)
class _InterpolatedPowerSpectrum:
    """Power-spectrum interface backed by an interpolation of ``sigma(R)``."""

    cosmology: Cosmology
    log_variance_spline: CubicSpline

    def sigma(self, radius: float, z: float = 0.0) -> float:
        """Return the RMS density fluctuation at comoving radius ``radius``."""
        if radius <= 0.0:
            raise ValueError("R must be positive.")

        mass = R_to_M(radius, self.cosmology)
        return float(
            np.exp(0.5 * self.log_variance_spline(np.log(mass)))
            * self.cosmology.growth_factor(z)
        )

    def dsigma_dR(self, radius: float, z: float = 0.0) -> float:
        """Return ``d sigma / dR`` in inverse comoving Mpc."""
        if radius <= 0.0:
            raise ValueError("R must be positive.")

        mass = R_to_M(radius, self.cosmology)
        log_mass = np.log(mass)
        sigma = self.sigma(radius, z)
        dlogS_dlogM = self.log_variance_spline(log_mass, 1)

        return float(1.5 * sigma * dlogS_dlogM / radius)


def _interpolated_power(cosmology: Cosmology, dn_dlnk: float = 0.0):
    """Tabulate the Eisenstein-Hu ``sigma(M)`` relation for fast integration."""
    spectrum = EH98PowerSpectrum(
        cosmology,
        dn_dlnk=dn_dlnk,
        k0=0.05,
    )
    log_mass = np.linspace(np.log(1e3), np.log(1e12), 400)
    log_variance = np.log(
        [
            spectrum.sigma(M_to_R(np.exp(value), cosmology)) ** 2
            for value in log_mass
        ]
    )
    return _InterpolatedPowerSpectrum(
        cosmology=cosmology,
        log_variance_spline=CubicSpline(log_mass, log_variance),
    )


def _box_count(mass_function, m_box: float, z: float) -> float:
    """Integrate a conditional halo mass function over the box's mass range."""

    def integrand(log_mass):
        mass = np.exp(log_mass)
        return mass_function.dndM_conditional(mass, m_box, 0.0, z) * mass

    count_density, _ = quad(
        integrand,
        np.log(M_MIN),
        np.log(m_box),
        limit=200,
    )
    return count_density * L_BOX**3


def _unconditional_box_count(
    mass_function: ShethTormenHaloMassFunction,
    m_box: float,
    z: float,
) -> float:
    """Integrate an unconditional halo mass function over the box's mass range."""

    def integrand(log_mass):
        mass = np.exp(log_mass)
        return mass_function.dndM_unconditional(mass, z) * mass

    count_density, _ = quad(
        integrand,
        np.log(M_MIN),
        np.log(m_box),
        limit=200,
    )
    return count_density * L_BOX**3


def _volterra_box_count(
    cosmology: Cosmology,
    power: _InterpolatedPowerSpectrum,
    m_box: float,
    z: float,
) -> float:
    """Integrate the numerical Volterra solution for the ST barrier."""
    s0 = power.sigma(M_to_R(m_box, cosmology), z) ** 2
    s_min = power.sigma(M_to_R(M_MIN, cosmology), z) ** 2
    barrier = ShethTormenBarrier(delta_c=DELTA_C)
    variance, crossing, _ = solve_volterra(
        S=s_min,
        S0=s0,
        delta0=0.0,
        barrier=barrier,
        nbS=VOLTERRA_NBS,
    )
    crossing_spline = CubicSpline(variance, crossing)

    def integrand(log_mass):
        mass = np.exp(log_mass)
        radius = M_to_R(mass, cosmology)
        sigma = power.sigma(radius, z)
        dsigma_dR = power.dsigma_dR(radius, z)
        dvariance_dmass = 2.0 * sigma * dsigma_dR * radius / (3.0 * mass)
        return (
            cosmology.rho_m_0
            * abs(dvariance_dmass)
            * float(crossing_spline(sigma**2))
        )

    count_density, _ = quad(
        integrand,
        np.log(M_MIN),
        np.log(m_box),
        limit=200,
    )
    return count_density * L_BOX**3


def _counts_at_redshift(
    z: float,
    cosmology: Cosmology,
    power: _InterpolatedPowerSpectrum,
) -> dict[str, float]:
    """Compute expected halo counts for each model at one redshift."""
    rho_m = cosmology.rho_m_0
    m_box = rho_m * L_BOX**3
    barkana = BarkanaFunction(delta_c=DELTA_C)
    crossing_st01 = ShethTormenFunction(
        barrier=ShethTormenBarrier(a=0.75, delta_c=DELTA_C),
        p=0.3,
    )
    counts = {
        "cosmic mean (ST01)": _unconditional_box_count(
            ShethTormenHaloMassFunction(
                crossing=crossing_st01,
                power=power,
            ),
            m_box,
            z,
        ),
        "extended Press-Schechter": _box_count(
            PressSchechterHaloMassFunction(
                crossing=PressSchechterFunction(delta_c=DELTA_C),
                power=power,
            ),
            m_box,
            z,
        ),
        "hybrid (B&L 2004)": _box_count(
            BarkanaHaloMassFunction(crossing=barkana, power=power),
            m_box,
            z,
        ),
        "Volterra ST barrier": _volterra_box_count(
            cosmology,
            power,
            m_box,
            z,
        ),
    }

    if INCLUDE_ST02:
        crossing_st02 = ShethTormenFunction(
            barrier=ShethTormenBarrier(delta_c=DELTA_C)
        )
        counts["extended ST (ST02)"] = _box_count(
            ShethTormenHaloMassFunction(
                crossing=crossing_st02,
                power=power,
            ),
            m_box,
            z,
        )

    return counts


def curves(
    z_grid: np.ndarray,
    cosmology: Cosmology,
    power: _InterpolatedPowerSpectrum,
    executor: Executor | None = None,
) -> dict[str, np.ndarray]:
    """Compute expected halo counts, optionally parallelized over redshift."""
    calculate = partial(
        _counts_at_redshift,
        cosmology=cosmology,
        power=power,
    )
    values = (
        executor.map(calculate, z_grid)
        if executor is not None
        else map(calculate, z_grid)
    )
    rows = list(values)
    return {
        model: np.asarray([row[model] for row in rows])
        for model in rows[0]
    }


if __name__ == "__main__":
    z_grid = np.linspace(14, 30, 33)
    lcdm_power = _interpolated_power(LCDM_COSMOLOGY)
    rsi_power = _interpolated_power(RSI_COSMOLOGY, dn_dlnk=-0.03)
    max_workers = min(4, os.cpu_count() or 1, 2 * len(z_grid))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        lcdm_counts = curves(
            z_grid,
            LCDM_COSMOLOGY,
            lcdm_power,
            executor,
        )
        rsi_counts = curves(
            z_grid,
            RSI_COSMOLOGY,
            rsi_power,
            executor,
        )

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    styles = {
        "cosmic mean (ST01)": (":", "black", "cosmic mean (ST01)"),
        "extended Press-Schechter": ("--", "black", "extended Press-Schechter"),
        "hybrid (B&L 2004)": ("-", "black", "hybrid (B&L 2004)"),
        "extended ST (ST02)": ("-", "red", "extended ST (ST02)"),
        "Volterra ST barrier": ("--", "cyan", "Volterra ST barrier"),
    }

    for model, (linestyle, color, label) in styles.items():
        if model not in lcdm_counts:
            continue
        ax.semilogy(
            z_grid,
            lcdm_counts[model],
            linestyle=linestyle,
            color=color,
            label=label,
        )
        ax.semilogy(
            z_grid,
            rsi_counts[model],
            linestyle=linestyle,
            color=color,
            label="_nolegend_",
        )

    ax.semilogy(
        LCDM_Z,
        LCDM_N,
        "ko",
        label=r"sim. $\Lambda$CDM (Yoshida)",
    )
    ax.semilogy(RSI_Z, RSI_N, "kD", label="sim. RSI (Yoshida)")

    ax.text(24.8, 170, r"$\Lambda$CDM")
    ax.text(15.6, 3.8, "RSI")
    ax.set_xlim(14, 30)
    ax.set_ylim(0.5, 1e3)
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"N($>7\times10^5\,M_\odot$) [Mpc$^{-3}$]")
    ax.legend(loc="upper right", fontsize=8)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig("fig4_lcdm_rsi.png", dpi=200)
    plt.show()
