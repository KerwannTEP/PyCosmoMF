"""Tests for cosmology, density-fluctuation fits, and power spectra."""

import numpy as np
import pytest

from pycosmomf.constants.cosmology import Cosmology, PLANCK2018, YOSHIDA2003
from pycosmomf.density import sigma_density, dsigma_density_dR
from pycosmomf.density import growth_factor as planck_growth_factor
from pycosmomf.density.density_fluctuations_eisentein1998 import EH98PowerSpectrum

COSMOLOGIES = [PLANCK2018, YOSHIDA2003]
IDS = [c.name for c in COSMOLOGIES]

RADII = np.logspace(np.log10(5e-4), np.log10(1e4), 100)


def _finite_difference(func, R, eps):
    """Estimate a function's derivative at ``R`` with a centered difference."""
    return (func(R * (1 + eps)) - func(R * (1 - eps))) / (2 * eps * R)


# --------------------------- Planck 2018 CAMB fit ----------------------------
class TestPlanckFit:
    """Tests for the Planck 2018 CAMB density-fluctuation fit."""

    def test_sigma8_normalization(self):
        """Match the Planck ``sigma8`` normalization at ``R = 8/h`` Mpc."""

        assert sigma_density(8.0 / PLANCK2018.h) == pytest.approx(
            PLANCK2018.sigma8, rel=1e-2
        )

    def test_dsigma_dR(self):
        """Match the analytic radius derivative to finite differences."""

        for R in RADII:
            numerical = _finite_difference(sigma_density, R, 1e-5)
            analytical = dsigma_density_dR(R)

            assert analytical == pytest.approx(numerical, rel=1e-5, abs=1e-10)

    @pytest.mark.parametrize("bad_R", [0.0, -1.0])
    def test_rejects_nonpositive_R(self, bad_R):
        """Reject non-positive radii in the fit and its derivative."""
        with pytest.raises(ValueError):
            sigma_density(bad_R)

        with pytest.raises(ValueError):
            dsigma_density_dR(bad_R)

    def test_growth_factor_matches_cosmology(self):
        """Match the Planck fit growth factor to the cosmology implementation."""
        z = np.array([0.0, 1.0, 10.0, 30.0])

        np.testing.assert_allclose(
            planck_growth_factor(z), PLANCK2018.growth_factor(z)
        )


# ------------------------- Eisenstein & Hu (1998) ----------------------------
@pytest.mark.parametrize("cosmo", COSMOLOGIES, ids=IDS)
class TestEH98:
    """Tests for the Eisenstein-Hu no-wiggle power spectrum."""

    def test_sigma8_normalization(self, cosmo):
        """Match the supplied cosmology's ``sigma8`` normalization."""

        ps = EH98PowerSpectrum(cosmo)

        assert ps.sigma(8.0 / cosmo.h) == pytest.approx(cosmo.sigma8, rel=1e-8)

    def test_uses_cosmology_parameters(self, cosmo):
        """Expose the cosmological parameters from the supplied model."""
        ps = EH98PowerSpectrum(cosmo)

        assert ps.omega_m == cosmo.omega_m
        assert ps.omega_b == cosmo.omega_b
        assert ps.h == cosmo.h
        assert ps.n_s == cosmo.n_s
        assert ps.sigma8 == cosmo.sigma8
        assert ps.t_cmb == cosmo.t_cmb

    def test_dsigma_dR(self, cosmo):
        """Match the analytic radius derivative to finite differences."""

        ps = EH98PowerSpectrum(cosmo)

        for R in RADII:
            numerical = _finite_difference(ps.sigma, R, 1e-4)
            analytical = ps.dsigma_dR(R)

            assert analytical == pytest.approx(numerical, rel=1e-6, abs=1e-10)

    def test_sigma_decreases_with_R(self, cosmo):
        """Verify that the RMS fluctuation decreases with smoothing radius."""
        ps = EH98PowerSpectrum(cosmo)
        sigma = np.array([ps.sigma(R) for R in RADII])

        assert np.all(np.diff(sigma) < 0.0)
        assert all(ps.dsigma_dR(R) < 0.0 for R in RADII)

    def test_transfer_function_limits(self, cosmo):
        """Check the transfer function's low- and high-wavenumber behavior."""
        ps = EH98PowerSpectrum(cosmo)

        assert ps.transfer(1e-5) == pytest.approx(1.0, abs=1e-3)
        assert ps.transfer(1e3) < 1e-3

        k = np.logspace(-4, 2, 200)
        assert np.all(np.diff(ps.transfer(k)) < 0.0)

    def test_growth_factor_matches_cosmology(self, cosmo):
        """Match the power-spectrum growth factor to its cosmology."""
        ps = EH98PowerSpectrum(cosmo)
        z = np.array([0.0, 1.0, 10.0, 30.0])

        np.testing.assert_allclose(ps.growth_factor(z), cosmo.growth_factor(z))

    @pytest.mark.parametrize("bad_R", [0.0, -1.0])
    def test_rejects_nonpositive_R(self, cosmo, bad_R):
        """Reject non-positive radii when evaluating sigma and its derivative."""
        ps = EH98PowerSpectrum(cosmo)

        with pytest.raises(ValueError):
            ps.sigma(bad_R)

        with pytest.raises(ValueError):
            ps.dsigma_dR(bad_R)


def test_eh98_power_law_slope_changes_with_ns():
    """Verify that a larger spectral index increases small-scale power."""

    base = EH98PowerSpectrum(YOSHIDA2003)
    blue = EH98PowerSpectrum(
        Cosmology.from_omegas(0.3, 0.04, 0.7, n_s=1.2, sigma8=0.9, t_cmb=2.725)
    )

    # same sigma8 by construction, so compare a much smaller scale
    assert blue.sigma(0.01) > base.sigma(0.01)


# ------------------------------ cross-checks ---------------------------------
def test_eh98_vs_camb_fit_planck():
    """
    Compare the Planck CAMB fit and sigma8-normalized EH98 spectrum.

    Allow for the quoted fit error and the approximation in the EH98 spectrum.
    """

    ps = EH98PowerSpectrum(PLANCK2018)

    for R in np.logspace(-1, 2, 10):    # 0.1 - 100 Mpc
        assert ps.sigma(R) == pytest.approx(sigma_density(R), rel=0.10)


# ----------------------------- Cosmology class -------------------------------
@pytest.mark.parametrize("cosmo", COSMOLOGIES, ids=IDS)
class TestCosmology:
    """Tests for cosmological background and growth calculations."""

    def test_growth_normalized_and_decreasing(self, cosmo):
        """Normalize growth at zero redshift and verify it decreases with z."""
        assert cosmo.growth_factor(0.0) == pytest.approx(1.0)

        z = np.linspace(0.0, 30.0, 100)
        assert np.all(np.diff(cosmo.growth_factor(z)) < 0.0)

    def test_closure(self, cosmo):
        """Satisfy the density closure relation and normalize ``E(0)``."""
        assert cosmo.omega_m + cosmo.omega_de + cosmo.omega_k == pytest.approx(1.0)
        assert cosmo.E(0.0) == pytest.approx(1.0)


def test_growth_matter_domination():
    """Recover ``D(z) = 1 / (1 + z)`` in an Einstein-de Sitter cosmology."""

    eds = Cosmology.from_omegas(1.0, 0.05, 0.7, n_s=1.0, sigma8=0.8)
    z = np.array([0.0, 1.0, 5.0, 20.0])

    np.testing.assert_allclose(eds.growth_factor(z), 1.0 / (1.0 + z), rtol=1e-10)
