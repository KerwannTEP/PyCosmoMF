
"""Compare the square root first-crossing approximation with Volterra."""

import numpy as np
import matplotlib.pyplot as plt

from pycosmomf.barriers import SquareRootBarrier
from pycosmomf.barriers import PressSchechterBarrier
from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.crossing_laws import SquareRootFunction
from pycosmomf.crossing_laws import PressSchechterFunction
from pycosmomf.crossing_laws import ShethTormenFunction
from pycosmomf.utils import solve_volterra


def test_square_root_volterra():
   
    # ------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------

    S0 = 8.18
    S = 150.0
    nbS = 1000
    delta0 = 0.8

    # ------------------------------------------------------------
    # Sheth-Tormen barrier and first-crossing function
    # ------------------------------------------------------------

    barrier = SquareRootBarrier()
    crossing = SquareRootFunction()

    # ------------------------------------------------------------
    # Volterra solution
    # ------------------------------------------------------------

    listS, listfS, listF = solve_volterra(
        S=S,
        S0=S0,
        delta0=delta0,
        barrier=barrier,
        nbS=nbS,
    )

    listfS_series = [crossing.f(s, S0, delta0) for s in listS]
    listF_series = [crossing.fcoll(s, S0, delta0) for s in listS]

    mask = (listS > S0 + 5) # Series converges away from S0

    np.testing.assert_allclose(
        listfS[mask],
        np.array(listfS_series)[mask],
        atol=1e-5,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        listF[mask],
        np.array(listF_series)[mask],
        atol=1e-5,
        rtol=0.0,
    )
    
def test_press_schechter_volterra():
   
    # ------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------

    S0 = 8.18
    S = 150.0
    nbS = 1000
    delta0 = 0.8

    # ------------------------------------------------------------
    # Sheth-Tormen barrier and first-crossing function
    # ------------------------------------------------------------

    barrier = PressSchechterBarrier()
    crossing = PressSchechterFunction()

    # ------------------------------------------------------------
    # Volterra solution
    # ------------------------------------------------------------

    listS, listfS, listF = solve_volterra(
        S=S,
        S0=S0,
        delta0=delta0,
        barrier=barrier,
        nbS=nbS,
    )

    listfS_series = [crossing.f(s, S0, delta0) for s in listS]
    listF_series = [crossing.fcoll(s, S0, delta0) for s in listS]

    mask = (listS > S0 + 5) # Series converges away from S0

    np.testing.assert_allclose(
        listfS[mask],
        np.array(listfS_series)[mask],
        atol=1e-5,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        listF[mask],
        np.array(listF_series)[mask],
        atol=5e-3,
        rtol=0.0,
    )
    
    
import numpy as np

from pycosmomf.barriers.linear import LinearBarrier
from pycosmomf.crossing_laws.linear import LinearFunction
from pycosmomf.utils.volterra_solver import solve_volterra


def test_linear_volterra():
    S0 = 8.18
    S = 150.0
    nbS = 1000
    delta0 = 0.8

    barrier = LinearBarrier()
    crossing = LinearFunction(barrier=barrier)

    listS, listfS, listF = solve_volterra(
        S=S,
        S0=S0,
        delta0=delta0,
        barrier=barrier,
        nbS=nbS,
    )

    listfS_series = np.array([
        crossing.f(s, S0, delta0) for s in listS
    ])
    listF_series = np.array([
        crossing.fcoll(s, S0, delta0) for s in listS
    ])

    # Exclude the region immediately above S0.
    mask = listS > S0 + 5.0

    # First-crossing distribution.
    np.testing.assert_allclose(
        listfS[mask],
        listfS_series[mask],
        atol=1e-5,
        rtol=0.0,
    )

    # Cumulative first-crossing distribution.
    np.testing.assert_allclose(
        listF[mask],
        listF_series[mask],
        atol=6e-3,
        rtol=0.0,
    )