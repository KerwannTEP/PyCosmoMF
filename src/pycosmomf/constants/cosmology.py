
"""Planck 2020 cosmological parameters."""

import math

# Physical constants
C_LIGHT = 299792.458       # km / s
G_NEWTON = 4.30091727e-9  # Mpc (km/s)^2 / Msun

# Hubble parameter
H0 = 67.32                 # km / s / Mpc
h = H0 / 100.0
H0_MPC_INV = H0 / C_LIGHT  # Mpc^-1

# Critical density at z = 0
RHO_CRIT_0 = 3.0 * H0**2 / (8.0 * math.pi * G_NEWTON)
# Msun / Mpc^3

# Density parameters multiplied by h^2 (Planck measurements)
OMEGA_B_H2 = 0.022383
OMEGA_C_H2 = 0.1201
OMEGA_M_H2 = 0.14314
OMEGA_K_H2 = 0.0
OMEGA_DE_H2 = 0.3101

# Dimensionless density parameters
OMEGA_B = OMEGA_B_H2 / h**2
OMEGA_C = OMEGA_C_H2 / h**2
OMEGA_M = OMEGA_M_H2 / h**2
OMEGA_K = OMEGA_K_H2 / h**2
OMEGA_DE = OMEGA_DE_H2 / h**2

# Primordial power spectrum
NS = 0.96605
SIGMA8 = 0.8120

# CMB temperature
T_CMB = 2.7255  # K

__all__ = [
    "C_LIGHT",
    "G_NEWTON",
    "H0",
    "h",
    "H0_MPC_INV",
    "RHO_CRIT_0",
    "OMEGA_B_H2",
    "OMEGA_C_H2",
    "OMEGA_M_H2",
    "OMEGA_K_H2",
    "OMEGA_DE_H2",
    "OMEGA_B",
    "OMEGA_C",
    "OMEGA_M",
    "OMEGA_K",
    "OMEGA_DE",
    "NS",
    "SIGMA8",
    "T_CMB",
]