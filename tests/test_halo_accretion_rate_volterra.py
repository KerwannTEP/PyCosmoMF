import math

import pytest

from pycosmomf.barriers import (
    LinearBarrier,
    PressSchechterBarrier,
    ShethTormenBarrier,
    SquareRootBarrier,
)
from pycosmomf.halo_accretion_rate.linear import LinearHaloAccretionRate
from pycosmomf.halo_accretion_rate.press_schechter import (
    PressSchechterHaloAccretionRate,
)
from pycosmomf.halo_accretion_rate.square_root import SquareRootHaloAccretionRate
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


def test_conditional_gap_coefficient_uses_present_day_double_barrier_solution():
    barrier = LinearBarrier(alpha=5.0, gamma=0.1)
    volterra = VolterraHaloAccretionRate(barrier=barrier, nbS=200)
    S1, S2, redshift = 0.5, 1.0, 0.2

    coefficient = volterra._conditional_gap_coefficient(S1, S2, redshift)
    gamma_present = barrier.gamma * volterra.cosmology.growth_factor(redshift)
    exact = math.exp(-0.5 * gamma_present**2 * (S2 - S1)) / math.sqrt(
        2.0 * math.pi * (S2 - S1) ** 3
    )

    assert coefficient == pytest.approx(exact, rel=5e-3)


@pytest.mark.parametrize("nbS", [100, 200, 400])
def test_default_gap_factors_scale_with_variance_grid(nbS):
    volterra = VolterraHaloAccretionRate(barrier=LinearBarrier(), nbS=nbS)
    base_factors = (0.4 / math.sqrt(0.5), 0.2 / math.sqrt(0.5), 0.1 / math.sqrt(0.5))
    refinement = math.sqrt(min(1.0, 200.0 / nbS))

    assert volterra.gap_factors == pytest.approx(
        tuple(factor * refinement for factor in base_factors)
    )


def test_explicit_gap_factors_override_grid_scaling():
    factors = (0.3, 0.2, 0.1)
    volterra = VolterraHaloAccretionRate(
        barrier=LinearBarrier(), nbS=400, gap_factors=factors
    )

    assert volterra.gap_factors == factors


@pytest.mark.parametrize("nbS", [100, 200, 400])
@pytest.mark.parametrize(
    "S1, S2, z1",
    [
        (0.25, 0.5, 0.0),
        (0.5, 1.0, 0.5),
        (1.0, 1.5, 1.0),
        (1.12, 10.5, 0.0),
    ],
)
def test_linear_volterra_rate_matches_analytic_rate(nbS, S1, S2, z1):
    volterra = VolterraHaloAccretionRate(barrier=LinearBarrier(), nbS=nbS)
    analytic = LinearHaloAccretionRate(power=volterra.power)

    assert volterra.d2R_dz1dS1(S1, z1, S2) == pytest.approx(
        analytic.d2R_dz1dS1(S1, z1, S2), rel=6e-3
    )


def test_linear_volterra_rate_is_zero_after_barrier_order_reverses():
    volterra = VolterraHaloAccretionRate(barrier=LinearBarrier())

    assert volterra.d2R_dz1dS1(3.0, 0.0, 4.0) == 0.0


@pytest.mark.parametrize(
    "S1, S2, redshift",
    [(0.5, 1.0, 0.0), (0.7, 1.0, 0.5), (0.85, 1.0, 0.0), (0.1, 1.0, 0.0)],
)
def test_square_root_analytic_rate_matches_volterra(S1, S2, redshift):
    analytic = SquareRootHaloAccretionRate()
    volterra = VolterraHaloAccretionRate(
        barrier=SquareRootBarrier(), power=analytic.power, nbS=400
    )

    assert analytic.d2R_dz1dS1(S1, redshift, S2) == pytest.approx(
        volterra.d2R_dz1dS1(S1, redshift, S2), rel=0.05
    )