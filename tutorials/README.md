# PyCosmoMF Tutorials

A series of practical guides focused on **how to use the package**, not the physics.

## Overview

These tutorials teach you the package API:

1. [Density Fluctuations](01_density_fluctuations.ipynb) - Using `sigma_density()` and `growth_factor()`
2. [Halo Mass Functions](02_unconditional_hmf.ipynb) - Using different `dndM_unconditional()` models
3. [Conditional Mass Functions](03_conditional_cmf.ipynb) - Using `dndM_conditional()`
4. [Progenitor Functions](04_progenitor_hmf.ipynb) - Using `dNdM_progenitors()`
5. [Formation Times](05_halo_formation_times.ipynb) - Using formation time functions
6. [Halo Accretion Rates](06_halo_accretion_rates.ipynb) - Comparing Press-Schechter and Sheth-Tormen rates
7. [Collapsed Mass Fractions](07_collapsed_mass_fraction.ipynb) - Conditional and unconditional Press-Schechter and Sheth-Tormen calculations
8. [Complete Workflow](08_complete_example.ipynb) - Combining multiple functions

## Running the Tutorials

### In Jupyter Notebook

Open any tutorial notebook in Jupyter:

```bash
# Start Jupyter
jupyter notebook tutorials/

# Or open a specific tutorial
jupyter notebook tutorials/01_density_fluctuations.ipynb
```

Then run the cells in order to learn how to use each function.

### From the Command Line

Convert a notebook to Python and run it:

```bash
# Using nbconvert
jupyter nbconvert --to script --execute tutorials/01_density_fluctuations.ipynb

# Or use jupytext
jupytext --to py tutorials/01_density_fluctuations.ipynb
python tutorials/01_density_fluctuations.py
```

## Tutorial Descriptions

### Tutorial 1: Density Fluctuations

**File:** `01_density_fluctuations.ipynb`

Learn to use the density variance functions:
- `sigma_density(R, z=0.0)` - Compute RMS density at radius R
- `dsigma_density_dR(R, z=0.0)` - Derivative with respect to R
- `growth_factor(z)` - Linear growth factor D(z)
- `EH98PowerSpectrum(cosmology=...)` - Compute `sigma()` and `dsigma_dR()` with a selected cosmology

**You'll learn:**
- How to call each function with different parameters
- What parameters are required vs optional
- How to work with arrays of values
- How to select a cosmology preset or construct a custom cosmology
- How to plot and compare the Planck 2018 fit, EH98, and precomputed CAMB reference data (requires Matplotlib)

### Tutorial 2: Unconditional Halo Mass Functions

**File:** `02_unconditional_hmf.ipynb`

Learn to use all available mass function models:
- `dndM_unconditional(M)` - Number density per unit mass

**Available models:**
- `PressSchechterHaloMassFunction()`
- `ShethTormenHaloMassFunction()`
- `WarrenHaloMassFunction()`
- `JenkinsHaloMassFunction()`
- `PeacockHaloMassFunction()`

**You'll learn:**
- How to instantiate each model
- How to call the same method on different models
- How to compare predictions

### Tutorial 3: Conditional Mass Functions

**File:** `03_conditional_cmf.ipynb`

Learn to use conditional abundances:
- `dndM_conditional(M, M0, delta0)` - Abundance in a region

**Parameters:**
- M: halo mass
- M0: region mass
- delta0: region's linear overdensity

**You'll learn:**
- How to vary each parameter independently
- How overdensity and region mass affect results

### Tutorial 4: Progenitor Functions

**File:** `04_progenitor_hmf.ipynb`

Learn to use progenitor/partitioning functions:
- `dNdM_progenitors(M2, z2, M1, z1)` - Number of progenitors

**Parameters:**
- M2: progenitor mass
- z2: progenitor redshift
- M1: main halo mass
- z1: main halo redshift

**Important:** Units are Msun^-1 (NOT Mpc^-3 Msun^-1)

**You'll learn:**
- How to call with different redshift pairs
- How to integrate to get total progenitor counts

### Tutorial 5: Formation Times

**File:** `05_halo_formation_times.ipynb`

Learn to use halo formation time functions:
- `probability_formation(z2, M1, z1)` - P(formed by z2)
- `differential_probability_formation(a, M1, a1)` - dP/da

**You'll learn:**
- How to compute formation probabilities
- How to access differential distributions

### Tutorial 6: Halo Accretion Rates

**File:** `06_halo_accretion_rates.ipynb`

Compare Press-Schechter and Sheth-Tormen rates across small mass and redshift
grids, including differential transitions, the per-time unit conversion, and
the present-day density convention.

### Tutorial 7: Collapsed Mass Fractions

**File:** `07_collapsed_mass_fraction.ipynb`

Use `fcoll_unconditional(S)` and `fcoll(S, S0, delta0)` to compare
Press-Schechter and Sheth-Tormen collapsed fractions, including a mass
threshold example, conversion from nonlinear to linear overdensity, and a plot
(requires Matplotlib).

### Tutorial 8: Complete Workflow

**File:** `08_complete_example.ipynb`

A realistic workflow combining all package functions:
- Computing density variance
- Evaluating mass functions
- Finding progenitors
- Computing formation times

Shows how all the pieces fit together in a real calculation.

## Running Multiple Examples

Each tutorial has multiple code cells showing different ways to use the functions:

```python
# Single value
sigma = sigma_density(8.0, z=2.0)

# Arrays of values
radii = np.array([1.0, 4.0, 8.0, 16.0])
for R in radii:
    sigma = sigma_density(R)
```

## Package Structure

The main modules you'll use:

- `pycosmomf.density` - Density variance functions
- `pycosmomf.halo_mass_functions` - Mass function models
- `pycosmomf.halo_accretion_rate` - Halo accretion-rate models
- `pycosmomf.halo_formation_times` - Formation time functions
- `pycosmomf.crossing_laws` - Mass function including first-crossing distributions and collapsed mass fractions.

All other modules are available but less commonly used in basic workflows.

---

**Start with Tutorial 1** and progress through the series. Each tutorial is independent but together they show the complete package API.
