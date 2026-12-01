import pytest

from pycosmomf.barriers import PressSchechterBarrier, ShethTormenBarrier
from pycosmomf.halo_accretion_rate.press_schechter import (
    PressSchechterHaloAccretionRate,
)
from pycosmomf.halo_accretion_rate.volterra import VolterraHaloAccretionRate


def test_volterra_unconditional_matches_constant_barrier_solution():
    volterra = VolterraHaloAccretionRate(
        barrier=PressSchechterBarrier(), nbS=100
    )
    analytic = PressSchechterHaloAccretionRate(power=volterra.power)
    variance = 1.0
    redshift = 0.5

    assert volterra._unconditional(variance, redshift) == pytest.approx(
        analytic.crossing.f_unconditional_0(variance, redshift), rel=2e-3
    )


def test_volterra_rate_matches_press_schechter_limit():
    volterra = VolterraHaloAccretionRate(
        barrier=PressSchechterBarrier(), nbS=100
    )
    analytic = PressSchechterHaloAccretionRate(power=volterra.power)

    rate_volterra = volterra.d2R_dz1dS1(0.5, 0.5, 1.0)
    rate_analytic = analytic.d2R_dz1dS1(0.5, 0.5, 1.0, epsz=1e-6)

    assert rate_volterra == pytest.approx(rate_analytic, rel=5e-3)


def test_volterra_class_accepts_sheth_tormen_barrier():
    volterra = VolterraHaloAccretionRate(
        barrier=ShethTormenBarrier(), nbS=100
    )

    assert volterra.d2R_dz1dS1(0.5, 0.0, 1.0) > 0.0