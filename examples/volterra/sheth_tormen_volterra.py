
"""Compare the ST first-crossing approximation with Volterra."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from pycosmomf.barriers import ShethTormenBarrier
from pycosmomf.crossing_laws import ShethTormenFunction
from pycosmomf.utils import solve_volterra

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

S0 = 1.0
S = 100.0
nbS = 1000
delta0 = 0.8

# ------------------------------------------------------------
# Sheth-Tormen barrier and first-crossing function
# ------------------------------------------------------------

barrier = ShethTormenBarrier()
crossing = ShethTormenFunction()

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

# ------------------------------------------------------------
# ST approximation
# ------------------------------------------------------------

def fcoll_ST_integrate(
    S: float,
    S0: float,
    delta0: float,
    epsabs: float = 1e-5,
    epsrel: float = 1e-5,
) -> float:

    if S <= S0:
        return 0.0

    result, _error = quad(
        lambda Sp: crossing.f(Sp, S0, delta0),
        S0,
        S,
        epsabs=epsabs,
        epsrel=epsrel,
    )

    return result


listfS_approx = [crossing.f(s, S0, delta0) for s in listS]
listF_approx = [crossing.fcoll(s, S0, delta0) for s in listS]
listF_approx = [crossing.fcoll(s, S0, delta0) for s in listS]
listF_approx_integrate = [fcoll_ST_integrate(s, S0, delta0) for s in listS]
# ------------------------------------------------------------
# First-crossing distribution
# ------------------------------------------------------------

mask = np.isfinite(listS) & np.isfinite(listF)
listS, listfS = listS[mask], listfS[mask]

plt.close("all")                        # drop any stale figures
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(listS, listfS, color="black", linestyle="-", label="Volterra")

ax.plot(listS, listfS_approx, color="red", linestyle="--",
        label="ST approximation")

ax.set(
    xlabel=r"$S$",
    ylabel=r"$f_{\mathrm{coll}}(S\mid S_0,\delta_0)$",
    xlim=(listS.min(), listS.max()),    # from the data, not from scalars S0/S
)

ax.legend(loc="upper left")
ax.minorticks_on()
ax.tick_params(which="both", direction="in", top=True, right=True)

fig.tight_layout()

fig.savefig("f_ST.png", dpi=150)      # check this file first
fig.canvas.draw()                       # force a full draw before the window opens
plt.show(block=True)

# ------------------------------------------------------------
# Collapsed fraction
# ------------------------------------------------------------

mask = np.isfinite(listS) & np.isfinite(listF)
listS, listF = listS[mask], listF[mask]

plt.close("all")                        # drop any stale figures
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(listS, listF, color="black", linestyle="-", label="Volterra")

ax.plot(listS, listF_approx, color="red", linestyle="--",
        label="ST approximation")

ax.plot(listS, listF_approx_integrate, color="blue", linestyle=":",
        label="ST integrate")

ax.set(
    xlabel=r"$S$",
    ylabel=r"$f_{\mathrm{coll}}(S\mid S_0,\delta_0)$",
    xlim=(listS.min(), listS.max()),    # from the data, not from scalars S0/S
)

ax.legend(loc="upper left")
ax.minorticks_on()
ax.tick_params(which="both", direction="in", top=True, right=True)

fig.tight_layout()

fig.savefig("f_coll_ST.png", dpi=150)      # check this file first
fig.canvas.draw()                       # force a full draw before the window opens
plt.show(block=True)