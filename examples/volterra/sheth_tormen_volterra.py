
"""Compare the ST first-crossing approximation with Volterra."""

import numpy as np
import matplotlib.pyplot as plt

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

listfS_approx = [crossing.f(s, S0, delta0) for s in listS]
listF_approx = [crossing.fcoll(s, S0, delta0) for s in listS]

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