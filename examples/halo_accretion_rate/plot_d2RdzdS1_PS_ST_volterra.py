import matplotlib.pyplot as plt
import numpy as np

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.halo_accretion_rate import (
    PressSchechterHaloAccretionRate,
    ShethTormenHaloAccretionRate,
    VolterraHaloAccretionRate,
)

S2 = 1.0
REDSHIFT = 0.0
EPSZ = 1e-5
NB_S = 200
S1_OVER_S2 = np.linspace(0.02, 0.98, 50)


def _rate_per_omega(model, S1: float) -> float:
    return model.d2R_dz1dS1(S1, REDSHIFT, S2, EPSZ)


def main():
    volterra = VolterraHaloAccretionRate(
        barrier=ShethTormenBarrier(),
        nbS=NB_S,
    )
    sheth_tormen = ShethTormenHaloAccretionRate()
    constant_barrier = PressSchechterHaloAccretionRate()

    variances = S1_OVER_S2 * S2
    volterra_rates = np.array(
        [_rate_per_omega(volterra, S1) for S1 in variances]
    )
    st_rates = np.array(
        [_rate_per_omega(sheth_tormen, S1) for S1 in variances]
    )
    constant_rates = np.array(
        [_rate_per_omega(constant_barrier, S1) for S1 in variances]
    )

    fig, axis = plt.subplots(figsize=(8, 6))
    axis.plot(
        S1_OVER_S2,
        volterra_rates,
        linestyle="none",
        marker="o",
        color="black",
        label="Volterra",
    )
    axis.plot(
        S1_OVER_S2,
        st_rates,
        color="blue",
        linewidth=1.8,
        label=r"ST approximation",
    )
    axis.plot(
        S1_OVER_S2,
        constant_rates,
        color="red",
        linestyle=":",
        linewidth=2.2,
        label="Constant barrier (EPS)",
    )
    axis.set_yscale("log")
    axis.set_xlabel(r"$S_1/S_2$")
    axis.set_ylabel(
        r"$\mathrm{d}^2 R / (\mathrm{d}z \, \mathrm{d}S_1)$ "
        r"($S_2=1$, $z=0$)"
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(1e-4, 300.0)
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig("d2RdzdS1_PS_ST_volterra.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
