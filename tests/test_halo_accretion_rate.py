import pytest

from pycosmomf.halo_accretion_rate.press_schechter import (
    PressSchechterHaloAccretionRate,
)
from pycosmomf.halo_accretion_rate.sheth_tormen import (
    ShethTormenHaloAccretionRate,
)


def test_sheth_tormen_rate_reduces_to_press_schechter_for_constant_barrier():
    sheth_tormen = ShethTormenHaloAccretionRate(a=1.0, beta=0.0)
    press_schechter = PressSchechterHaloAccretionRate(power=sheth_tormen.power)

    rate_st = sheth_tormen.d2R_dz1dS1(0.5, 1.0, 1.0)
    rate_ps = press_schechter.d2R_dz1dS1(0.5, 1.0, 1.0, epsz=1e-6)

    assert rate_st == pytest.approx(rate_ps, rel=2e-5)


def test_sheth_tormen_rate_is_zero_when_variance_order_is_invalid():
    sheth_tormen = ShethTormenHaloAccretionRate()

    assert sheth_tormen.d2R_dz1dS1(0.5, 1.0, 0.5) == 0.0