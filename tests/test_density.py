"""Tests for cosmology, density-fluctuation fits, and power spectra."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pycosmomf.constants.cosmology import PLANCK2018, YOSHIDA2003, Cosmology
from pycosmomf.density import (
    DEFAULT_POWER_SPECTRUM,
    PLANCK2018_CAMB_SIGMA_FIT,
    CAMBPowerSpectrum,
    Planck2018CAMBSigmaFit,
    dsigma_density_dR,
    sigma_density,
)
from pycosmomf.density import (
    growth_factor as planck_growth_factor,
)
from pycosmomf.density.density_fluctuations_eisentein1998 import EH98PowerSpectrum
from pycosmomf.halo_mass_functions import (
    BarkanaHaloMassFunction,
    LinearHaloMassFunction,
    PressSchechterHaloMassFunction,
    ShethTormenHaloMassFunction,
    SquareRootHaloMassFunction,
)

COSMOLOGIES = [PLANCK2018, YOSHIDA2003]
IDS = [c.name for c in COSMOLOGIES]

RADII = np.logspace(np.log10(5e-4), np.log10(1e4), 100)


def _finite_difference(func, R, eps):
    """Estimate a function's derivative at ``R`` with a centered difference."""
    return (func(R * (1 + eps)) - func(R * (1 - eps))) / (2 * eps * R)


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


def test_eh98_default_cosmology_is_planck2018():
    """Use Planck 2018 when no cosmology is supplied."""
    assert EH98PowerSpectrum().cosmology is PLANCK2018


def test_default_density_functions_use_planck_eh98():
    """Use the default Planck-normalized EH98 provider for public functions."""
    assert DEFAULT_POWER_SPECTRUM.cosmology is PLANCK2018

    for R in (0.01, 8.0, 100.0):
        assert sigma_density(R) == pytest.approx(DEFAULT_POWER_SPECTRUM.sigma(R))
        assert dsigma_density_dR(R) == pytest.approx(
            DEFAULT_POWER_SPECTRUM.dsigma_dR(R)
        )

    for bad_R in (0.0, -1.0):
        with pytest.raises(ValueError):
            sigma_density(bad_R)
        with pytest.raises(ValueError):
            dsigma_density_dR(bad_R)


def test_planck2018_camb_sigma_fit_derivative():
    """Match the fit's analytic derivative to centered finite differences."""
    fit = PLANCK2018_CAMB_SIGMA_FIT
    assert isinstance(fit, Planck2018CAMBSigmaFit)

    radii = np.logspace(np.log10(fit.min_radius), np.log10(fit.max_radius), 100)
    for radius in radii[1:-1]:
        numerical = _finite_difference(fit.sigma, radius, 1e-5)
        assert fit.dsigma_dR(radius) == pytest.approx(numerical, rel=2e-7)


def test_planck2018_camb_sigma_fit_matches_sigma8():
    """Keep the fitted sigma at 8 h^-1 Mpc close to Planck 2018 sigma8."""
    assert PLANCK2018_CAMB_SIGMA_FIT.cosmology is PLANCK2018
    radius_sigma8 = 8.0 / PLANCK2018.h

    assert PLANCK2018_CAMB_SIGMA_FIT.sigma(radius_sigma8) == pytest.approx(
        PLANCK2018.sigma8, rel=0.01
    )


def test_planck2018_camb_sigma_fit_can_drive_halo_mass_function():
    """Use the fitted sigma and derivative in a halo-mass-function calculation."""
    hmf = PressSchechterHaloMassFunction(power=PLANCK2018_CAMB_SIGMA_FIT)

    assert hmf.cosmology is PLANCK2018
    assert np.isfinite(hmf.dndM_unconditional(1e12))
    assert hmf.dndM_unconditional(1e12) > 0.0


def test_planck2018_camb_sigma_fit_domain():
    """Evaluate the closed fit interval and reject radii outside it."""
    fit = PLANCK2018_CAMB_SIGMA_FIT
    assert fit.sigma(fit.min_radius) == pytest.approx(11.662057056356852)
    assert fit.sigma(fit.max_radius) == pytest.approx(4.3322118689323306e-05)

    for bad_radius in (0.0, -1.0, np.nan, np.inf, fit.min_radius / 2, fit.max_radius * 2):
        with pytest.raises(ValueError):
            fit.sigma(bad_radius)
        with pytest.raises(ValueError):
            fit.dsigma_dR(bad_radius)


def test_growth_factor_matches_planck_cosmology():
    """Use Planck growth by default in the density module."""
    z = np.array([0.0, 1.0, 10.0, 30.0])
    np.testing.assert_allclose(planck_growth_factor(z), PLANCK2018.growth_factor(z))


@pytest.mark.parametrize(
    "cosmology",
    [
        PLANCK2018,
        YOSHIDA2003,
        Cosmology.from_omegas(0.3, 0.04, 0.7, n_s=0.96, sigma8=0.8, omega_k=0.1),
    ],
)
def test_growth_factor_derivative_matches_finite_difference(cosmology):
    redshifts = np.array([-0.3, 0.0, 0.5, 1.0, 5.0, 30.0])
    step = 1e-5 * (1.0 + redshifts)
    expected = (
        cosmology.growth_factor(redshifts + step)
        - cosmology.growth_factor(redshifts - step)
    ) / (2.0 * step)

    np.testing.assert_allclose(
        cosmology.growth_factor_derivative(redshifts), expected, rtol=1e-8, atol=1e-10
    )
    assert cosmology.growth_factor_derivative(0.5) == pytest.approx(expected[2], rel=1e-8)


def test_growth_factor_derivative_einstein_de_sitter():
    cosmology = Cosmology.from_omegas(1.0, 0.04, 0.7, n_s=0.96, sigma8=0.8)
    redshifts = np.array([0.0, 0.5, 2.0, 10.0])

    np.testing.assert_allclose(
        cosmology.growth_factor_derivative(redshifts), -1.0 / (1.0 + redshifts) ** 2
    )


@pytest.mark.parametrize(
    "mass_function_class",
    [
        LinearHaloMassFunction,
        PressSchechterHaloMassFunction,
        ShethTormenHaloMassFunction,
        SquareRootHaloMassFunction,
        BarkanaHaloMassFunction,
    ],
)
def test_halo_mass_functions_use_default_planck_eh98(mass_function_class):
    """Use the default Planck EH98 provider in every halo-mass-function class."""
    assert mass_function_class().power is DEFAULT_POWER_SPECTRUM


def test_eh98_power_law_slope_changes_with_ns():
    """Verify that a larger spectral index increases small-scale power."""

    base = EH98PowerSpectrum(YOSHIDA2003)
    blue = EH98PowerSpectrum(
        Cosmology.from_omegas(0.3, 0.04, 0.7, n_s=1.2, sigma8=0.9, t_cmb=2.725)
    )

    # same sigma8 by construction, so compare a much smaller scale
    assert blue.sigma(0.01) > base.sigma(0.01)


def test_camb_power_spectrum_computes_and_converts_spectrum(monkeypatch):
    """Normalize CAMB's h-scaled output and integrate its tabulated spectrum."""
    calls = {}

    class FakeParams:
        def __init__(self):
            self.InitPower = SimpleNamespace(
                set_params=lambda **kwargs: calls.update(init_power=kwargs)
            )

        def set_cosmology(self, **kwargs):
            calls["cosmology"] = kwargs

        def set_matter_power(self, **kwargs):
            calls["matter_power"] = kwargs

    class FakeResults:
        def get_matter_power_spectrum(self, **kwargs):
            calls["spectrum"] = kwargs
            kh = np.geomspace(kwargs["minkh"], kwargs["maxkh"], kwargs["npoints"])
            return kh, np.array([0.0]), np.full((1, len(kh)), 4.0)

        def get_sigma8_0(self):
            return 0.5

    monkeypatch.setitem(
        sys.modules,
        "camb",
        SimpleNamespace(CAMBparams=FakeParams, get_results=lambda params: FakeResults()),
    )

    power = CAMBPowerSpectrum(k_min=1e-3, k_max=10.0, n_k=128)

    assert calls["cosmology"]["H0"] == 100.0 * PLANCK2018.h
    assert calls["cosmology"]["mnu"] == 0.0
    assert calls["matter_power"]["nonlinear"] is False
    assert calls["spectrum"]["npoints"] == 128
    expected_pk = 4.0 / power.h**3 * (power.sigma8 / 0.5) ** 2
    assert power.power_spectrum(power.k_min) == pytest.approx(expected_pk)

    radius = 8.0
    numerical = _finite_difference(power.sigma, radius, 1e-5)
    assert power.dsigma_dR(radius) == pytest.approx(numerical, rel=2e-7)
    assert power.cosmology is PLANCK2018


@pytest.fixture(scope="module")
def computed_camb_power_spectrum():
    """Build the real CAMB provider, skipping when its optional binary is unavailable."""
    try:
        return CAMBPowerSpectrum()
    except (ImportError, OSError) as exc:
        if os.environ.get("PYCOSMOMF_REQUIRE_CAMB") == "1":
            pytest.fail(f"CAMB is required but unavailable in this environment: {exc}")
        pytest.skip(f"CAMB is unavailable in this environment: {exc}")


def test_camb_power_spectrum_matches_sigma8(computed_camb_power_spectrum):
    """Match CAMB's integrated sigma at 8 h^-1 Mpc to the cosmological sigma8."""
    radius_sigma8 = 8.0 / computed_camb_power_spectrum.h

    assert computed_camb_power_spectrum.sigma(radius_sigma8) == pytest.approx(
        computed_camb_power_spectrum.sigma8, rel=5e-3
    )


@pytest.mark.parametrize("radius", np.logspace(-2, 3, 25))
def test_camb_power_spectrum_derivative_finite_difference(
    computed_camb_power_spectrum, radius
):
    """Compare CAMB's integrated derivative to finite differences over radius."""
    numerical = _finite_difference(computed_camb_power_spectrum.sigma, radius, 1e-4)

    assert computed_camb_power_spectrum.dsigma_dR(radius) == pytest.approx(
        numerical, rel=2e-5, abs=1e-10
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_min": 0.0},
        {"k_min": 1.0, "k_max": 1.0},
        {"n_k": 2},
    ],
)
def test_camb_power_spectrum_rejects_invalid_grid(kwargs):
    """Validate the integration grid before attempting to load CAMB."""
    with pytest.raises(ValueError):
        CAMBPowerSpectrum(**kwargs)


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
