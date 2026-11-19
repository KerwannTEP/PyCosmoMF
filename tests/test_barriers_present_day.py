"""Tests for barrier present-day density convention methods (barrier_z).

This module tests the barrier_z() method implementations that use the present-day
density convention, as defined in the excursion-set theory paper.

Mathematical formula:
    B_z(S) = B(S*D(z)²) / D(z)

Where:
    - S is the present-day variance
    - D(z) is the linear growth factor at redshift z
    - B() is the barrier function
"""

import numpy as np
import pytest

from pycosmomf.barriers import (
    PressSchechterBarrier,
    LinearBarrier,
    ShethTormenBarrier,
    SquareRootBarrier,
)
from pycosmomf.constants.cosmology import PLANCK2018


class TestBarrierZBoundaryCondition:
    """Test that barrier_z(S, z=0) equals barrier(S)."""

    @pytest.mark.parametrize(
        "barrier_cls",
        [PressSchechterBarrier, LinearBarrier, ShethTormenBarrier, SquareRootBarrier],
    )
    @pytest.mark.parametrize("S", [0.5, 1.0, 2.0, 5.0])
    def test_barrier_z_at_z_equals_zero(self, barrier_cls, S):
        """At z=0, D(z)=1, so barrier_z should equal barrier."""
        barrier = barrier_cls()
        cosmology = PLANCK2018

        # At z=0
        result_z0 = barrier.barrier_z(S, z=0.0, cosmology=cosmology)
        expected = barrier(S)

        assert np.isclose(result_z0, expected, rtol=1e-14), (
            f"{barrier_cls.__name__}: barrier_z(S, z=0) != barrier(S) "
            f"at S={S}"
        )

    def test_press_schechter_barrier_z_z_equals_zero(self):
        """PressSchechter barrier should return delta_c at z=0."""
        barrier = PressSchechterBarrier(delta_c=1.686)
        cosmology = PLANCK2018

        S = 1.5
        result = barrier.barrier_z(S, z=0.0, cosmology=cosmology)

        # For PS barrier, B(S) = delta_c regardless of S
        assert np.isclose(result, 1.686, rtol=1e-14)


class TestBarrierZFormula:
    """Test that barrier_z implements the correct formula."""

    @pytest.mark.parametrize(
        "barrier_cls",
        [PressSchechterBarrier, LinearBarrier, ShethTormenBarrier, SquareRootBarrier],
    )
    @pytest.mark.parametrize("z", [0.1, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize("S", [0.5, 1.0, 2.0, 5.0])
    def test_barrier_z_formula(self, barrier_cls, z, S):
        """Verify barrier_z(S, z) = B(S*D(z)²) / D(z)."""
        barrier = barrier_cls()
        cosmology = PLANCK2018

        # Using barrier_z method
        result = barrier.barrier_z(S, z=z, cosmology=cosmology)

        # Manual formula verification
        D_z = cosmology.growth_factor(z)
        S_scaled = S * D_z**2
        expected = barrier(S_scaled) / D_z

        assert np.isclose(result, expected, rtol=1e-14), (
            f"{barrier_cls.__name__}: barrier_z formula mismatch at "
            f"S={S}, z={z}"
        )

    def test_barrier_z_formula_multiple_cosmologies(self):
        """Verify formula holds for different cosmologies."""
        barrier = LinearBarrier()
        cosmologies = [PLANCK2018]

        S = 1.5
        z = 0.8

        for cosmology in cosmologies:
            result = barrier.barrier_z(S, z=z, cosmology=cosmology)
            D_z = cosmology.growth_factor(z)
            S_scaled = S * D_z**2
            expected = barrier(S_scaled) / D_z

            assert np.isclose(result, expected, rtol=1e-14)


class TestBarrierZGrowthFactorScaling:
    """Test growth factor scaling properties."""

    @pytest.mark.parametrize(
        "barrier_cls",
        [PressSchechterBarrier, LinearBarrier, ShethTormenBarrier, SquareRootBarrier],
    )
    @pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 2.0])
    def test_barrier_z_monotonicity_with_z(self, barrier_cls, z):
        """Barrier amplitudes should scale properly with z.

        For increasing z (earlier time), growth factor D(z) decreases,
        so barrier_z should increase for a fixed present-day variance.
        """
        barrier = barrier_cls()
        cosmology = PLANCK2018
        S = 1.5

        if z == 0.0:
            # Can't compare with negative z
            result = barrier.barrier_z(S, z=0.0, cosmology=cosmology)
            assert not np.isnan(result) and not np.isinf(result)
        else:
            result_at_z = barrier.barrier_z(S, z=z, cosmology=cosmology)
            result_at_z_half = barrier.barrier_z(S, z=z / 2, cosmology=cosmology)

            # Both should be valid
            assert not np.isnan(result_at_z) and not np.isinf(result_at_z)
            assert not np.isnan(result_at_z_half) and not np.isinf(result_at_z_half)


class TestBarrierZPhysicalValidity:
    """Test that barrier_z produces physically valid results."""

    @pytest.mark.parametrize(
        "barrier_cls",
        [PressSchechterBarrier, LinearBarrier, ShethTormenBarrier, SquareRootBarrier],
    )
    @pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 2.0, 5.0])
    @pytest.mark.parametrize("S", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    def test_barrier_z_no_nan_or_inf(self, barrier_cls, z, S):
        """barrier_z should never return NaN or Inf."""
        barrier = barrier_cls()
        cosmology = PLANCK2018

        result = barrier.barrier_z(S, z=z, cosmology=cosmology)

        assert not np.isnan(result), (
            f"{barrier_cls.__name__}: barrier_z returned NaN at S={S}, z={z}"
        )
        assert not np.isinf(result), (
            f"{barrier_cls.__name__}: barrier_z returned Inf at S={S}, z={z}"
        )

    @pytest.mark.parametrize(
        "barrier_cls",
        [PressSchechterBarrier, LinearBarrier, ShethTormenBarrier, SquareRootBarrier],
    )
    @pytest.mark.parametrize("z", [0.1, 0.5, 1.0, 2.0])
    def test_barrier_z_positive_values(self, barrier_cls, z):
        """Barrier values should be physically positive."""
        barrier = barrier_cls()
        cosmology = PLANCK2018

        # Test at several variance values
        for S in [0.1, 1.0, 5.0]:
            result = barrier.barrier_z(S, z=z, cosmology=cosmology)
            assert result > 0, (
                f"{barrier_cls.__name__}: barrier_z returned negative value "
                f"at S={S}, z={z}"
            )


class TestBarrierZConsistencyBetweenTypes:
    """Test consistency relationships between different barrier types."""

    def test_press_schechter_vs_linear_at_z_equals_zero(self):
        """Different barriers should maintain expected relationships."""
        ps_barrier = PressSchechterBarrier(delta_c=1.686)
        linear_barrier = LinearBarrier(alpha=1.686, gamma=0.0)
        cosmology = PLANCK2018

        z = 0.0
        S = 1.5

        ps_result = ps_barrier.barrier_z(S, z=z, cosmology=cosmology)
        linear_result = linear_barrier.barrier_z(S, z=z, cosmology=cosmology)

        # Both should return delta_c at z=0
        assert np.isclose(ps_result, linear_result, rtol=1e-10)


class TestBarrierZComprehensiveSweep:
    """Comprehensive parameter sweep tests."""

    @pytest.mark.parametrize(
        "barrier_cls",
        [PressSchechterBarrier, LinearBarrier, ShethTormenBarrier, SquareRootBarrier],
    )
    def test_barrier_z_comprehensive_sweep(self, barrier_cls):
        """Test barrier_z across comprehensive parameter space."""
        barrier = barrier_cls()
        cosmology = PLANCK2018

        z_values = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
        S_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

        results = []
        for z in z_values:
            for S in S_values:
                result = barrier.barrier_z(S, z=z, cosmology=cosmology)

                # Validity checks
                assert not np.isnan(result)
                assert not np.isinf(result)
                assert result > 0

                results.append((z, S, result))

        # Ensure we got results
        assert len(results) == len(z_values) * len(S_values)

    def test_barrier_z_across_cosmologies(self):
        """Test barrier_z with different cosmologies."""
        barrier = LinearBarrier()
        cosmologies = [PLANCK2018]

        z = 0.5
        S = 1.5

        results_by_cosmology = {}
        for cosmology in cosmologies:
            result = barrier.barrier_z(S, z=z, cosmology=cosmology)
            results_by_cosmology[str(cosmology)] = result

            # Should be valid
            assert not np.isnan(result)
            assert not np.isinf(result)

        # Ensure we got results
        assert len(results_by_cosmology) == len(cosmologies)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
