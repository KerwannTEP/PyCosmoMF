
import math

import pytest

from pycosmomf.utils import R_to_M, M_to_R
from pycosmomf.constants import RHO_CRIT_0, OMEGA_M


# ------------------------------------------------------------
# Radius <-> mass conversions
# ------------------------------------------------------------

def test_R_to_M():
    """Test conversion from comoving radius to enclosed mass."""
    R = 1.0
    rho_m = RHO_CRIT_0 * OMEGA_M

    expected = (4.0 * math.pi / 3.0) * rho_m * R**3

    assert R_to_M(R) == pytest.approx(expected, rel=1e-12)


def test_M_to_R():
    """Test conversion from enclosed mass to comoving radius."""
    M = 1.0e12
    rho_m = RHO_CRIT_0 * OMEGA_M

    expected = (3.0 * M / (4.0 * math.pi * rho_m))**(1.0 / 3.0)

    assert M_to_R(M) == pytest.approx(expected, rel=1e-12)


def test_mass_radius_roundtrip():
    """Test consistency of the two inverse conversions."""
    radii = [0.01, 0.1, 1.0, 10.0, 100.0]

    for R in radii:
        M = R_to_M(R)
        R_back = M_to_R(M)

        assert R_back == pytest.approx(R, rel=1e-12)


def test_radius_mass_roundtrip():
    """Test consistency of the two inverse conversions."""
    masses = [1e8, 1e10, 1e12, 1e14, 1e16]

    for M in masses:
        R = M_to_R(M)
        M_back = R_to_M(R)

        assert M_back == pytest.approx(M, rel=1e-12)


# ------------------------------------------------------------
# Invalid inputs
# ------------------------------------------------------------

@pytest.mark.parametrize("R", [0.0, -1.0, -100.0])
def test_R_to_M_invalid(R):
    """Test that non-positive radii raise ValueError."""
    with pytest.raises(ValueError, match="R must be positive"):
        R_to_M(R)


@pytest.mark.parametrize("M", [0.0, -1.0, -1e12])
def test_M_to_R_invalid(M):
    """Test that non-positive masses raise ValueError."""
    with pytest.raises(ValueError, match="M must be positive"):
        M_to_R(M)
