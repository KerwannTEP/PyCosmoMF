"""Tests for unconditional fitting-formula crossing laws."""

import pytest
from scipy.integrate import quad

from pycosmomf.crossing_laws import (
    JenkinsFunction,
    PeacockFunction,
    WarrenFunction,
)


@pytest.mark.parametrize(
    "function",
    [
        WarrenFunction(),
        JenkinsFunction(),
        PeacockFunction(),
    ],
)
def test_fcoll_unconditional_is_integral_of_f(function):
    """Each fitted collapsed fraction integrates its crossing distribution."""
    S = 10.0
    integral, _ = quad(
        function.f_unconditional,
        0.0,
        S,
        epsabs=1e-10,
        epsrel=1e-9,
    )

    assert function.fcoll_unconditional(S) == pytest.approx(
        integral,
        rel=1e-8,
        abs=1e-10,
    )


@pytest.mark.parametrize(
    "function",
    [
        WarrenFunction(),
        JenkinsFunction(),
        PeacockFunction(),
    ],
)
def test_unconditional_fits_return_zero_for_nonpositive_variance(function):
    """Unconditional fit methods follow the other crossing-law APIs."""
    assert function.f_unconditional(0.0) == 0.0
    assert function.f_unconditional(-1.0) == 0.0
    assert function.fcoll_unconditional(0.0) == 0.0
    assert function.fcoll_unconditional(-1.0) == 0.0
