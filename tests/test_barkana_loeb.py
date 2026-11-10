"""Tests for the Barkana-Loeb conditional first-crossing distribution."""

import pytest

from pycosmomf.crossing_laws import BarkanaFunction


def test_barkana_continuation_is_signed_above_critical_overdensity():
    """The conditional formula changes sign across delta_c."""
    crossing = BarkanaFunction()
    offset = 0.2
    below = crossing.f(2.0, 0.5, crossing.delta_c - offset)
    above = crossing.f(2.0, 0.5, crossing.delta_c + offset)

    assert below > 0.0
    assert above == pytest.approx(-below)


def test_barkana_continuation_is_zero_at_critical_overdensity():
    """The signed continuation vanishes at delta0=delta_c."""
    crossing = BarkanaFunction()

    assert crossing.f(2.0, 0.5, crossing.delta_c) == 0.0
