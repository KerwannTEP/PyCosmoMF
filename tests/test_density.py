import numpy as np
import pytest

from pycosmomf.constants.cosmology import h, SIGMA8
from pycosmomf.density import sigma_density


def test_sigma8_normalization():
    """Check sigma(R=8/h Mpc) against the cosmological sigma8 parameter."""

    assert sigma_density(8.0 / h) == pytest.approx(SIGMA8, rel=1e-2)

