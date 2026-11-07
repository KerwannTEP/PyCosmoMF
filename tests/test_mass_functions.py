# test exact fcoll against integrations

import pytest
from scipy.integrate import quad

from pycosmomf.crossing_laws import LinearFunction
from pycosmomf.crossing_laws import PressSchechterFunction
from pycosmomf.crossing_laws import SquareRootFunction

def test_linear_fcoll_conditional():
    """Check that conditional fcoll is the integral of conditional f."""

    function = LinearFunction()

    S0 = 1.0
    S = 10.0
    delta0 = 0.2

    integral, error = quad(
        lambda Sp: function.f(Sp, S0, delta0),
        S0,
        S,
        epsabs=1e-10,
        epsrel=1e-10,
    )

    expected = function.fcoll(S, S0, delta0)

    assert integral == pytest.approx(expected, rel=1e-8, abs=1e-10)


def test_linear_fcoll_unconditional():
    """Check that unconditional fcoll is the integral of unconditional f."""

    function = LinearFunction()

    S = 10.0

    integral, error = quad(
        function.f_unconditional,
        0.0,
        S,
        epsabs=1e-10,
        epsrel=1e-10,
    )

    expected = function.fcoll_unconditional(S)

    assert integral == pytest.approx(expected, rel=1e-8, abs=1e-10)
    

def test_press_schechter_fcoll_conditional():
    """Check that conditional fcoll is the integral of conditional f."""

    function = PressSchechterFunction()

    S0 = 1.0
    S = 10.0
    delta0 = 0.2

    integral, error = quad(
        lambda Sp: function.f(Sp, S0, delta0),
        S0,
        S,
        epsabs=1e-10,
        epsrel=1e-10,
    )

    expected = function.fcoll(S, S0, delta0)

    assert integral == pytest.approx(expected, rel=1e-8, abs=1e-10)


def test_press_schechter_fcoll_unconditional():
    """Check that unconditional fcoll is the integral of unconditional f."""

    function = PressSchechterFunction()

    S = 10.0

    integral, error = quad(
        function.f_unconditional,
        0.0,
        S,
        epsabs=1e-10,
        epsrel=1e-10,
    )

    expected = function.fcoll_unconditional(S)

    assert integral == pytest.approx(expected, rel=1e-8, abs=1e-10)
    

def test_square_root_fcoll_conditional():
    """Check that conditional fcoll is the integral of conditional f."""

    function = SquareRootFunction()

    S0 = 1.0
    S = 10.0
    delta0 = 0.2

    Smin = S0 * (1.0 + 1e-6)

    integral, error = quad(
        lambda Sp: function.f(Sp, S0, delta0),
        Smin,
        S,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=500,
    )

    expected = (
        function.fcoll(S, S0, delta0)
        - function.fcoll(Smin, S0, delta0)
    )

    assert integral == pytest.approx(expected, rel=1e-8, abs=1e-10)


def test_square_root_fcoll_unconditional():
    """Check that unconditional fcoll is the integral of unconditional f."""

    function = SquareRootFunction()

    Smin = 1.0
    S = 10.0

    integral, error = quad(
        function.f_unconditional,
        Smin,
        S,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=500,
    )

    expected = (
        function.fcoll_unconditional(S)
        - function.fcoll_unconditional(Smin)
    )

    assert integral == pytest.approx(expected, rel=1e-8, abs=1e-10)