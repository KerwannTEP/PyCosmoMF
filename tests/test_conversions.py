"""Tests for cosmological radius, mass, and overdensity conversions."""

import math

import pytest

from pycosmomf.utils import R_to_M, M_to_R
from pycosmomf.constants import PLANCK2018, YOSHIDA2003

COSMOLOGIES = [PLANCK2018, YOSHIDA2003]
IDS = [c.name for c in COSMOLOGIES]


def _rho_m(cosmo):
    """Compute mean comoving matter density independently of ``rho_m_0``."""
    return cosmo.omega_m * cosmo.rho_crit_0


# ------------------------------------------------------------
# Radius <-> mass conversions
# ------------------------------------------------------------

def test_R_to_M():
    """Test conversion from comoving radius to enclosed mass (default: Planck)."""
    R = 1.0

    expected = (4.0 * math.pi / 3.0) * _rho_m(PLANCK2018) * R**3

    assert R_to_M(R) == pytest.approx(expected, rel=1e-12)


def test_M_to_R():
    """Test conversion from enclosed mass to comoving radius (default: Planck)."""
    M = 1.0e12

    expected = (3.0 * M / (4.0 * math.pi * _rho_m(PLANCK2018)))**(1.0 / 3.0)

    assert M_to_R(M) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("cosmo", COSMOLOGIES, ids=IDS)
def test_R_to_M_explicit_cosmology(cosmo):
    """Use the supplied cosmology when converting radius to mass."""
    R = 2.5

    expected = (4.0 * math.pi / 3.0) * _rho_m(cosmo) * R**3

    assert R_to_M(R, cosmo) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("cosmo", COSMOLOGIES, ids=IDS)
def test_M_to_R_explicit_cosmology(cosmo):
    """Use the supplied cosmology when converting mass to radius."""
    M = 1.0e10

    expected = (3.0 * M / (4.0 * math.pi * _rho_m(cosmo)))**(1.0 / 3.0)

    assert M_to_R(M, cosmo) == pytest.approx(expected, rel=1e-12)


def test_default_cosmology_is_planck():
    """Use Planck 2018 when no cosmology is supplied."""
    assert R_to_M(1.0) == R_to_M(1.0, PLANCK2018)
    assert M_to_R(1e12) == M_to_R(1e12, PLANCK2018)


def test_cosmology_changes_conversion():
    """Different mean densities must give different masses/radii."""
    assert R_to_M(1.0, YOSHIDA2003) != pytest.approx(R_to_M(1.0, PLANCK2018), rel=1e-3)
    assert M_to_R(1e12, YOSHIDA2003) != pytest.approx(M_to_R(1e12, PLANCK2018), rel=1e-3)


@pytest.mark.parametrize("cosmo", COSMOLOGIES, ids=IDS)
def test_mass_radius_roundtrip(cosmo):
    """Test consistency of the two inverse conversions."""
    radii = [0.01, 0.1, 1.0, 10.0, 100.0]

    for R in radii:
        M = R_to_M(R, cosmo)
        R_back = M_to_R(M, cosmo)

        assert R_back == pytest.approx(R, rel=1e-12)


@pytest.mark.parametrize("cosmo", COSMOLOGIES, ids=IDS)
def test_radius_mass_roundtrip(cosmo):
    """Test consistency of the two inverse conversions."""
    masses = [1e8, 1e10, 1e12, 1e14, 1e16]

    for M in masses:
        R = M_to_R(M, cosmo)
        M_back = R_to_M(R, cosmo)

        assert M_back == pytest.approx(M, rel=1e-12)


# ------------------------------------------------------------
# Invalid inputs
# ------------------------------------------------------------

@pytest.mark.parametrize("R", [0.0, -1.0, -100.0])
def test_R_to_M_invalid(R):
    """Reject non-positive radii when converting to mass."""
    with pytest.raises(ValueError, match="R must be positive"):
        R_to_M(R)


@pytest.mark.parametrize("M", [0.0, -1.0, -1e12])
def test_M_to_R_invalid(M):
    """Reject non-positive masses when converting to radius."""
    with pytest.raises(ValueError, match="M must be positive"):
        M_to_R(M)
