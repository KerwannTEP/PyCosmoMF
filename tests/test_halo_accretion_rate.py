from pycosmomf.halo_accretion_rate.sheth_tormen import (
    ShethTormenHaloAccretionRate,
)


def test_sheth_tormen_rate_is_zero_when_variance_order_is_invalid():
    sheth_tormen = ShethTormenHaloAccretionRate()

    assert sheth_tormen.d2R_dz1dS1(0.5, 1.0, 0.5) == 0.0