"""Tests for unconditional fitted halo mass functions."""

import math

import pytest

from pycosmomf.crossing_laws import JenkinsFunction, PeacockFunction, WarrenFunction
from pycosmomf.density import DEFAULT_POWER_SPECTRUM
from pycosmomf.halo_mass_functions import (
    JenkinsHaloMassFunction,
    PeacockHaloMassFunction,
    WarrenHaloMassFunction,
)


class PowerSpectrumStub:
    """Power spectrum with simple analytic variance and derivative."""

    cosmology = DEFAULT_POWER_SPECTRUM.cosmology

    def sigma(self, radius: float, z: float = 0.0) -> float:
        return radius**-0.5

    def dsigma_dR(self, radius: float, z: float = 0.0) -> float:
        return -0.5 * radius**-1.5


@pytest.mark.parametrize(
    ("mass_function_type", "crossing_type"),
    [
        (WarrenHaloMassFunction, WarrenFunction),
        (JenkinsHaloMassFunction, JenkinsFunction),
        (PeacockHaloMassFunction, PeacockFunction),
    ],
)
def test_fitted_unconditional_mass_function(mass_function_type, crossing_type):
    """Fitted HMFs convert f(S) to number density per unit mass."""
    mass = 1.0e12
    mass_function = mass_function_type(power=PowerSpectrumStub())
    radius = (3.0 * mass / (4.0 * math.pi * mass_function.rho_m)) ** (1.0 / 3.0)
    variance = 1.0 / radius
    variance_derivative = -variance / (3.0 * mass)
    expected = (
        mass_function.rho_m
        / mass
        * crossing_type().f_unconditional(variance)
        * abs(variance_derivative)
    )

    assert isinstance(mass_function.crossing, crossing_type)
    assert mass_function.dndM_unconditional(mass) == pytest.approx(expected)
