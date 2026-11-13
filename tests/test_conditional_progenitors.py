"""Tests for conditional progenitor abundances and formation times."""

import pytest

from pycosmomf.constants import YOSHIDA2003
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.halo_formation_times import PressSchechterHaloFormationTime
from pycosmomf.halo_mass_functions import (
    LinearHaloMassFunction,
    PressSchechterHaloMassFunction,
    ShethTormenHaloMassFunction,
    SquareRootHaloMassFunction,
)


@pytest.mark.parametrize(
    ("mass_function", "method_name"),
    [
        (PressSchechterHaloMassFunction(), "dNdM_progenitors"),
        (LinearHaloMassFunction(), "dNdM_progenitors"),
        (ShethTormenHaloMassFunction(), "dNdM_progenitors"),
        (SquareRootHaloMassFunction(), "dNdM_progenitors"),
    ],
)
def test_conditional_progenitor_mass_function_formula(mass_function, method_name):
    """Progenitor counts use M1/M2 and the redshift-scaled variance derivative."""
    M2 = 1.0e12
    M1 = 1.0e14
    z2 = 1.0
    z1 = 0.0

    S2, dS2_dM2 = mass_function._variance_and_derivative(M2)
    S1, _ = mass_function._variance_and_derivative(M1)
    Dz2 = mass_function.cosmology.growth_factor(z2)
    Dz1 = mass_function.cosmology.growth_factor(z1)
    expected_f = mass_function.crossing.f_double_barrier(
        S2 * Dz2**2,
        z2,
        S1 * Dz1**2,
        z1,
        cosmology=mass_function.cosmology,
    )
    expected = M1 / M2 * expected_f * abs(dS2_dM2) * Dz2**2

    result = getattr(mass_function, method_name)(M2, z2, M1, z1)

    assert result == pytest.approx(expected)


def test_progenitor_growth_uses_power_spectrum_cosmology():
    """The HMF and crossing law use one cosmology for redshift scaling."""
    power = EH98PowerSpectrum(YOSHIDA2003)
    mass_function = PressSchechterHaloMassFunction(power=power)
    M2 = 1.0e10
    M1 = 1.0e12
    z2 = 1.0
    z1 = 0.0

    S2, dS2_dM2 = mass_function._variance_and_derivative(M2)
    S1, _ = mass_function._variance_and_derivative(M1)
    Dz2 = power.cosmology.growth_factor(z2)
    Dz1 = power.cosmology.growth_factor(z1)
    expected_f = mass_function.crossing.f_double_barrier(
        S2 * Dz2**2,
        z2,
        S1 * Dz1**2,
        z1,
        cosmology=power.cosmology,
    )

    assert mass_function.dNdM_progenitors(M2, z2, M1, z1) == pytest.approx(
        M1 / M2 * expected_f * abs(dS2_dM2) * Dz2**2
    )


def test_formation_time_exports_and_differential_probability():
    """The exported formation-time class exposes its differential method."""
    formation = PressSchechterHaloFormationTime()

    probability = formation.differential_probability_formation(
        a2=0.5,
        M1=1.0e12,
        a1=0.8,
    )

    assert probability >= 0.0
