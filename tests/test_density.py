import numpy as np
import pytest

from pycosmomf.constants.cosmology import h, SIGMA8
from pycosmomf.density import sigma_density, dsigma_density_dR


def test_sigma8_normalization():
    """Check sigma(R=8/h Mpc) against the cosmological sigma8 parameter."""

    assert sigma_density(8.0 / h) == pytest.approx(SIGMA8, rel=1e-2)


def test_dsigma_density_dR():
    """Check analytical d sigma / dR against finite differences."""

    radii = np.logspace(np.log10(5e-4), np.log10(1e4), 100)

    eps = 1e-5

    for R in radii:
        numerical = (
            sigma_density(R * (1 + eps))
            - sigma_density(R * (1 - eps))
        ) / (2 * eps * R)

        analytical = dsigma_density_dR(R)

        assert analytical == pytest.approx(
            numerical, rel=1e-5, abs=1e-10
        )