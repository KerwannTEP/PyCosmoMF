"""Plot the simulation points of Barkana & Loeb (2004) Fig. 4
(data originally from Yoshida et al. 2003, Fig. 5).

Values were read by eye from a screenshot, so they are approximate
(roughly +/-5-10% for the larger values).
"""
import matplotlib.pyplot as plt

# LCDM (filled circles): redshift, N(> 7e5 Msun) per comoving Mpc^3
lcdm_z = [16.3, 17.1, 18.2, 19.2, 20.1, 21.1, 21.9,
          22.9, 23.9, 25.1, 25.9, 26.8, 27.9, 29.0]
lcdm_n = [330, 280, 210, 150, 110, 85, 62,
          42, 24, 17, 11, 8, 8, 2]

# RSI (filled diamonds)
rsi_z = [16.3, 17.1, 18.2, 19.2, 20.1, 21.1]
rsi_n = [23, 15, 8, 5, 2, 1]

fig, ax = plt.subplots(figsize=(6, 6))
ax.semilogy(lcdm_z, lcdm_n, "ko", label=r"$\Lambda$CDM")
ax.semilogy(rsi_z, rsi_n, "kD", label="RSI")

ax.set_xlim(14, 30)
ax.set_ylim(0.5, 1e3)
ax.set_xlabel("Redshift")
ax.set_ylabel(r"N($>7\times10^5\,M_\odot$) [Mpc$^{-3}$]")
ax.legend()
ax.tick_params(which="both", direction="in", top=True, right=True)

fig.tight_layout()
fig.savefig("fig4_points.png", dpi=200)
plt.show()