"""Plot Press-Schechter and Sheth-Tormen HMF comparisons against hmf."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hmf import MassFunction

from pycosmomf.constants import DELTA_C, PLANCK2018, Cosmology
from pycosmomf.density import (
    PLANCK2018_CAMB_SIGMA_FIT,
    EH98PowerSpectrum,
    Planck2018CAMBSigmaFit,
)
from pycosmomf.halo_mass_functions import (
    PressSchechterHaloMassFunction,
    ShethTormenHaloMassFunction,
)


@dataclass(frozen=True)
class GrowthScaledSigmaProvider:
    """Apply linear growth to a redshift-zero sigma provider."""

    base: EH98PowerSpectrum | Planck2018CAMBSigmaFit
    redshift: float

    @property
    def cosmology(self) -> Cosmology:
        """Return the cosmology used by the underlying spectrum."""
        return self.base.cosmology

    @property
    def growth_factor(self) -> float:
        """Return the linear growth factor normalized to ``D(0) = 1``."""
        return float(self.cosmology.growth_factor(self.redshift))

    def sigma(self, radius: float) -> float:
        """Return ``sigma(R, z) = D(z) sigma(R, 0)``."""
        return self.growth_factor * self.base.sigma(radius)

    def dsigma_dR(self, radius: float) -> float:
        """Return the radius derivative of ``sigma(R, z)``."""
        return self.growth_factor * self.base.dsigma_dR(radius)


def _plot_comparison(
    *,
    hmf_model: str,
    hmf_params: dict[str, float] | None,
    mass_function_class: type[
        PressSchechterHaloMassFunction | ShethTormenHaloMassFunction
    ],
    title: str,
    output_filename: str,
) -> None:
    """Calculate and save one model's comparison across redshift."""
    h = PLANCK2018.h
    min_mass = 1e8
    max_mass = 1e16
    redshifts = tuple(np.arange(0.0, 31.0, 5.0))
    mass_functions = {}
    masses = None
    base_power = EH98PowerSpectrum(PLANCK2018)
    fitted_power = PLANCK2018_CAMB_SIGMA_FIT
    hmf_cosmology = {
        "H0": PLANCK2018.H0,
        "Om0": PLANCK2018.omega_m,
        "Ob0": PLANCK2018.omega_b,
        "Tcmb0": PLANCK2018.t_cmb,
    }

    for redshift in redshifts:
        reference = MassFunction(
            Mmin=np.log10(min_mass * h),
            Mmax=np.log10(max_mass * h),
            dlog10m=0.1,
            hmf_model=hmf_model,
            hmf_params=hmf_params,
            delta_c=DELTA_C,
            z=redshift,
            cosmo_params=hmf_cosmology,
            sigma_8=PLANCK2018.sigma8,
            n=PLANCK2018.n_s,
            transfer_model="EH_NoBAO",
            filter_model="TopHat",
        )

        # hmf uses Msun/h and h^4 Mpc^-3 Msun^-1 for mass and dn/dM.
        masses = reference.m / h
        reference_dndm = reference.dndm * h**4

        power_at_redshift = GrowthScaledSigmaProvider(
            base=base_power,
            redshift=redshift,
        )
        pycosmomf = mass_function_class(power=power_at_redshift)
        pycosmomf_dndm = np.array(
            [pycosmomf.dndM_unconditional(float(mass)) for mass in masses]
        )
        fitted_power_at_redshift = GrowthScaledSigmaProvider(
            base=fitted_power,
            redshift=redshift,
        )
        pycosmomf_fitted = mass_function_class(power=fitted_power_at_redshift)
        pycosmomf_fitted_dndm = np.array(
            [pycosmomf_fitted.dndM_unconditional(float(mass)) for mass in masses]
        )
        mass_functions[redshift] = (
            reference_dndm,
            pycosmomf_dndm,
            pycosmomf_fitted_dndm,
        )

    assert masses is not None
    print(f"{title}: mass range {masses[0]:.3g}–{masses[-1]:.3g} Msun")
    print(f"{title}: {masses.size} mass bins")

    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(redshifts)))
    for color, (redshift, (reference_dndm, _, _)) in zip(
        colors, mass_functions.items()
    ):
        ax.loglog(
            masses,
            reference_dndm,
            color=color,
            label=f"hmf z={redshift:g}",
        )
    for color, (redshift, (_, pycosmomf_dndm, _)) in zip(
        colors, mass_functions.items()
    ):
        darker_color = tuple(np.asarray(color[:3]) * 0.55)
        ax.loglog(
            masses,
            pycosmomf_dndm,
            color=darker_color,
            linestyle="--",
            linewidth=2.0,
            zorder=3,
            label=f"PyCosmoMF z={redshift:g}",
        )
    for color, (redshift, (_, _, fitted_dndm)) in zip(
        colors, mass_functions.items()
    ):
        fitted_color = tuple(np.asarray(color[:3]) * 0.82)
        ax.loglog(
            masses,
            fitted_dndm,
            color=fitted_color,
            linestyle=":",
            linewidth=2.5,
            zorder=4,
            label=f"PyCosmoMF fitted sigma z={redshift:g}",
        )
    ax.set_xlabel(r"Halo mass $M$ [$M_\odot$]")
    ax.set_ylabel(r"$dn/dM$ [Mpc$^{-3}\,M_\odot^{-1}$]")
    max_dndm = max(
        float(np.max(curve))
        for curves in mass_functions.values()
        for curve in curves
    )
    ax.set_ylim(bottom=1e-30, top=max(1e-29, max_dndm * 1.25))
    ax.legend(ncol=3)
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle(f"Unconditional {title} HMF ({PLANCK2018.name})")
    fig.tight_layout()
    output_path = Path(__file__).with_name(output_filename)
    fig.savefig(output_path, dpi=200)
    print(f"Saved plot to {output_path}")


def main():
    """Generate both unconditional mass-function comparison figures."""
    _plot_comparison(
        hmf_model="PS",
        hmf_params=None,
        mass_function_class=PressSchechterHaloMassFunction,
        title="Press-Schechter",
        output_filename="compare_unconditional_hmf.png",
    )
    _plot_comparison(
        hmf_model="SMT",
        hmf_params={"a": 0.707, "p": 0.3},
        mass_function_class=ShethTormenHaloMassFunction,
        title="Sheth-Tormen",
        output_filename="compare_unconditional_sheth_tormen_hmf.png",
    )
    plt.show()


if __name__ == "__main__":
    main()
