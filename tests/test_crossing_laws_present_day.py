"""Tests for crossing law present-day density convention methods.

This module tests the f_0(), fcoll_0(), f_double_barrier_0(), and related
methods that use the present-day density convention.

Mathematical formulas:
    f₀(S|S₀,δ₀) = f_z(S_z|S₀_z,δ₀_z) · D(z)²
    where: S_z = S·D(z)², S₀_z = S₀·D(z)², δ₀_z = δ₀·D(z)
    
    f₀(S₂|S₁,δ₁) = f_z₂(S₂_z₂|S₁_z₂,δ₁_z₂) · D(z₂)²
"""

import numpy as np
import pytest
from scipy.integrate import quad

from pycosmomf.crossing_laws import (
    PressSchechterFunction,
    LinearFunction,
    ShethTormenFunction,
    SquareRootFunction,
    WarrenFunction,
    BarkanaFunction,
)
from pycosmomf.constants.cosmology import PLANCK2018


class TestConditionalFirstCrossingBoundaryCondition:
    """Test that f_0(S, S0, delta0, z=0) equals f(S, S0, delta0)."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize(
        "S,S0,delta0", [(2.5, 1.0, 0.8), (3.0, 1.5, 0.5), (5.0, 2.0, 1.0)]
    )
    def test_f_0_at_z_equals_zero(self, crossing_cls, S, S0, delta0):
        """At z=0, f_0 should equal f."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        # At z=0
        result_z0 = crossing.f_0(S, S0, delta0, z=0.0, cosmology=cosmology)
        expected = crossing.f(S, S0, delta0)

        assert np.isclose(result_z0, expected, rtol=1e-10), (
            f"{crossing_cls.__name__}: f_0(S, S0, delta0, z=0) != f(S, S0, delta0) "
            f"at S={S}, S0={S0}, delta0={delta0}"
        )

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize(
        "S,S0,delta0", [(2.5, 1.0, 0.8), (3.0, 1.5, 0.5), (5.0, 2.0, 1.0)]
    )
    def test_fcoll_0_at_z_equals_zero(self, crossing_cls, S, S0, delta0):
        """At z=0, fcoll_0 should equal fcoll."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        # At z=0
        result_z0 = crossing.fcoll_0(S, S0, delta0, z=0.0, cosmology=cosmology)
        expected = crossing.fcoll(S, S0, delta0)

        assert np.isclose(result_z0, expected, rtol=1e-10), (
            f"{crossing_cls.__name__}: fcoll_0(S, S0, delta0, z=0) != fcoll(S, S0, delta0) "
            f"at S={S}, S0={S0}, delta0={delta0}"
        )


class TestConditionalFirstCrossingEquivalence:
    """Test that f_0 matches transformed redshift-z results."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize("z", [0.1, 0.5, 1.0, 2.0])
    def test_f_0_equivalence_to_transformed_f(self, crossing_cls, z):
        """f_0 should equal transformed redshift-z f."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S = 2.5
        S0 = 1.0
        delta0 = 1.5

        # Method A: Use f_0
        result_present = crossing.f_0(S, S0, delta0, z=z, cosmology=cosmology)

        # Method B: Transform to redshift-z and apply formula
        D_z = cosmology.growth_factor(z)
        S_z = S * D_z**2
        S0_z = S0 * D_z**2
        delta0_z = delta0 * D_z
        result_z = crossing.f(S_z, S0_z, delta0_z) * D_z**2

        assert np.isclose(result_present, result_z, rtol=1e-10), (
            f"{crossing_cls.__name__}: f_0 not equivalent to transformed f "
            f"at z={z}"
        )

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize("z", [0.1, 0.5, 1.0, 2.0])
    def test_fcoll_0_equivalence_to_transformed_fcoll(self, crossing_cls, z):
        """fcoll_0 should equal transformed redshift-z fcoll."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S = 2.5
        S0 = 1.0
        delta0 = 1.5

        # Method A: Use fcoll_0
        result_present = crossing.fcoll_0(S, S0, delta0, z=z, cosmology=cosmology)

        # Method B: Transform to redshift-z
        D_z = cosmology.growth_factor(z)
        S_z = S * D_z**2
        S0_z = S0 * D_z**2
        delta0_z = delta0 * D_z
        result_z = crossing.fcoll(S_z, S0_z, delta0_z)

        assert np.isclose(result_present, result_z, rtol=1e-10), (
            f"{crossing_cls.__name__}: fcoll_0 not equivalent to transformed fcoll "
            f"at z={z}"
        )


class TestConditionalFirstCrossingPhysicalValidity:
    """Test physical properties of f_0 and fcoll_0."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize(
        "S,S0,delta0", [(2.5, 1.0, 0.8), (3.0, 1.5, 0.5), (5.0, 2.0, 1.0)]
    )
    def test_f_0_non_negative(self, crossing_cls, z, S, S0, delta0):
        """f_0 should be non-negative."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        result = crossing.f_0(S, S0, delta0, z=z, cosmology=cosmology)

        assert result >= 0, (
            f"{crossing_cls.__name__}: f_0 returned negative value "
            f"at S={S}, S0={S0}, delta0={delta0}, z={z}"
        )

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize(
        "S,S0,delta0", [(2.5, 1.0, 0.8), (3.0, 1.5, 0.5), (5.0, 2.0, 1.0)]
    )
    def test_fcoll_0_bounded(self, crossing_cls, z, S, S0, delta0):
        """fcoll_0 should be between 0 and 1."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        result = crossing.fcoll_0(S, S0, delta0, z=z, cosmology=cosmology)

        assert 0 <= result <= 1, (
            f"{crossing_cls.__name__}: fcoll_0 out of bounds [0,1] "
            f"at S={S}, S0={S0}, delta0={delta0}, z={z}"
        )

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    @pytest.mark.parametrize("z", [0.1, 0.5, 1.0, 2.0])
    def test_f_0_no_nan_or_inf(self, crossing_cls, z):
        """f_0 should not return NaN or Inf."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S = 2.5
        S0 = 1.0
        delta0 = 1.5

        result = crossing.f_0(S, S0, delta0, z=z, cosmology=cosmology)

        assert not np.isnan(result), (
            f"{crossing_cls.__name__}: f_0 returned NaN at z={z}"
        )
        assert not np.isinf(result), (
            f"{crossing_cls.__name__}: f_0 returned Inf at z={z}"
        )


class TestConditionalFirstCrossingMonotonicity:
    """Test monotonicity properties of f_0 and fcoll_0."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    def test_fcoll_0_monotonically_increasing(self, crossing_cls):
        """fcoll_0 should increase with S."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S0 = 1.0
        delta0 = 1.5
        z = 0.5

        S_values = [1.5, 2.0, 2.5, 3.0]
        fcoll_values = [
            crossing.fcoll_0(S, S0, delta0, z=z, cosmology=cosmology)
            for S in S_values
        ]

        # Check monotonic increase
        for i in range(len(fcoll_values) - 1):
            assert fcoll_values[i] <= fcoll_values[i + 1], (
                f"{crossing_cls.__name__}: fcoll_0 not monotonically increasing"
            )


class TestDoubleBarrierBoundaryCondition:
    """Test that f_double_barrier_0 reduces correctly at z=0."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
        ],
    )
    @pytest.mark.parametrize(
        "S2,S1", [(4.0, 2.0), (5.0, 2.5), (6.0, 3.0)]
    )
    def test_f_double_barrier_0_at_z1_z2_equals_zero(self, crossing_cls, S2, S1):
        """When both z1=0 and z2=0, should reduce to base case."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        z1 = 0.0
        z2 = 0.0

        result = crossing.f_double_barrier_0(S2, z2, S1, z1, cosmology=cosmology)

        # Should match f_double_barrier at z=0
        expected = crossing.f_double_barrier(S2, z2, S1, z1, cosmology=cosmology)

        assert np.isclose(result, expected, rtol=1e-10), (
            f"{crossing_cls.__name__}: f_double_barrier_0 incorrect at z1=z2=0"
        )


class TestDoubleBarrierEquivalence:
    """Test that f_double_barrier_0 matches transformed redshift-z results."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
        ],
    )
    @pytest.mark.parametrize(
        "z2,z1", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)]
    )
    def test_f_double_barrier_0_equivalence(self, crossing_cls, z2, z1):
        """f_double_barrier_0 should equal transformed redshift-z result."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S2 = 3.0
        S1 = 1.5

        # Method A: Use f_double_barrier_0
        result_present = crossing.f_double_barrier_0(
            S2, z2, S1, z1, cosmology=cosmology
        )

        # Method B: Transform to redshift-z
        D_z2 = cosmology.growth_factor(z2)
        D_z1 = cosmology.growth_factor(z1)

        S2_z2 = S2 * D_z2**2
        S1_z1 = S1 * D_z1**2

        result_z = crossing.f_double_barrier(
            S2_z2, z2, S1_z1, z1, cosmology=cosmology
        )
        result_z *= D_z2**2

        assert np.isclose(result_present, result_z, rtol=1e-10), (
            f"{crossing_cls.__name__}: f_double_barrier_0 not equivalent to "
            f"transformed f_double_barrier at z1={z1}, z2={z2}"
        )

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
        ],
    )
    @pytest.mark.parametrize(
        "z2,z1", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)]
    )
    def test_fcoll_double_barrier_0_equivalence(self, crossing_cls, z2, z1):
        """fcoll_double_barrier_0 should equal transformed redshift-z result."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S2 = 3.0
        S1 = 1.5

        # Method A: Use fcoll_double_barrier_0
        result_present = crossing.fcoll_double_barrier_0(
            S2, z2, S1, z1, cosmology=cosmology
        )

        # Method B: Transform to redshift-z
        D_z2 = cosmology.growth_factor(z2)
        D_z1 = cosmology.growth_factor(z1)

        S2_z2 = S2 * D_z2**2
        S1_z1 = S1 * D_z1**2

        result_z = crossing.fcoll_double_barrier(
            S2_z2, z2, S1_z1, z1, cosmology=cosmology
        )

        assert np.isclose(result_present, result_z, rtol=1e-10), (
            f"{crossing_cls.__name__}: fcoll_double_barrier_0 not equivalent to "
            f"transformed fcoll_double_barrier at z1={z1}, z2={z2}"
        )


class TestDoubleBarrierPhysicalValidity:
    """Test physical properties of double barrier functions."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
        ],
    )
    @pytest.mark.parametrize(
        "z2,z1", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)]
    )
    def test_f_double_barrier_0_non_negative(self, crossing_cls, z2, z1):
        """f_double_barrier_0 should be non-negative."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S2 = 3.0
        S1 = 1.5

        result = crossing.f_double_barrier_0(S2, z2, S1, z1, cosmology=cosmology)

        assert result >= 0, (
            f"{crossing_cls.__name__}: f_double_barrier_0 returned negative value"
        )

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
        ],
    )
    @pytest.mark.parametrize(
        "z2,z1", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)]
    )
    def test_fcoll_double_barrier_0_bounded(self, crossing_cls, z2, z1):
        """fcoll_double_barrier_0 should be between 0 and 1."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        S2 = 3.0
        S1 = 1.5

        result = crossing.fcoll_double_barrier_0(
            S2, z2, S1, z1, cosmology=cosmology
        )

        assert 0 <= result <= 1, (
            f"{crossing_cls.__name__}: fcoll_double_barrier_0 out of bounds [0,1]"
        )


class TestUnconditionalPresentDay:
    """Test unconditional present-day methods."""

    def test_f_unconditional_0_at_z_equals_zero(self):
        """At z=0, f_unconditional_0 should equal f_unconditional."""
        crossing = WarrenFunction()
        cosmology = PLANCK2018

        S = 2.0

        result_z0 = crossing.f_unconditional_0(S, z=0.0, cosmology=cosmology)
        expected = crossing.f_unconditional(S)

        assert np.isclose(result_z0, expected, rtol=1e-10)

    def test_f_unconditional_0_equivalence(self):
        """f_unconditional_0 should match transformed result."""
        crossing = WarrenFunction()
        cosmology = PLANCK2018

        S = 2.0
        z = 0.5

        # Method A
        result_present = crossing.f_unconditional_0(S, z=z, cosmology=cosmology)

        # Method B
        D_z = cosmology.growth_factor(z)
        S_z = S * D_z**2
        result_z = crossing.f_unconditional(S_z) * D_z**2

        assert np.isclose(result_present, result_z, rtol=1e-10)


class TestPresentDayComprehensiveSweep:
    """Comprehensive parameter sweep tests."""

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
            LinearFunction,
            ShethTormenFunction,
            SquareRootFunction,
            BarkanaFunction,
        ],
    )
    def test_f_0_comprehensive_sweep(self, crossing_cls):
        """Test f_0 across parameter space."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        z_values = [0.0, 0.1, 0.5, 1.0, 2.0]
        S_values = [1.5, 2.0, 2.5, 3.0]
        S0_delta0_pairs = [(1.0, 0.8), (1.5, 0.5), (1.0, 1.0)]

        for z in z_values:
            for S in S_values:
                for S0, delta0 in S0_delta0_pairs:
                    if S > S0:  # f_0 is only defined for S > S0
                        result = crossing.f_0(S, S0, delta0, z=z, cosmology=cosmology)

                        assert not np.isnan(result)
                        assert not np.isinf(result)
                        assert result >= 0

    @pytest.mark.parametrize(
        "crossing_cls",
        [
            PressSchechterFunction,
        ],
    )
    def test_f_double_barrier_0_comprehensive_sweep(self, crossing_cls):
        """Test f_double_barrier_0 across parameter space."""
        crossing = crossing_cls()
        cosmology = PLANCK2018

        z_values = [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0)]
        S_pairs = [(4.0, 2.0), (5.0, 2.5), (6.0, 3.0)]

        for z2, z1 in z_values:
            for S2, S1 in S_pairs:
                result = crossing.f_double_barrier_0(
                    S2, z2, S1, z1, cosmology=cosmology
                )

                assert not np.isnan(result)
                assert not np.isinf(result)
                assert result >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
