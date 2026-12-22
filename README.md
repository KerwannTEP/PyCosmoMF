# PyCosmoMF

[![Tests](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/tests.yml/badge.svg)](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/tests.yml)
[![Documentation](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/docs.yml/badge.svg)](https://kerwanntep.github.io/PyCosmoMF/)
[![PyPI](https://img.shields.io/pypi/v/PyCosmoMF.svg)](https://pypi.org/project/PyCosmoMF/)

PyCosmoMF is a Python package for cosmological halo mass functions and excursion-set theory. It brings together analytic barrier models, first-crossing distributions, collapsed-fraction calculations, and density-fluctuation utilities for studying structure formation in CDM-like cosmologies.

If you use PyCosmoMF in your research, please cite
[Tep et al. (2026)](https://arxiv.org/abs/2612.32615)
(BibTeX on the [citation page](https://kerwanntep.github.io/PyCosmoMF/citing.html)).

📖 **Documentation:** https://kerwanntep.github.io/PyCosmoMF/

- **[User guide](https://kerwanntep.github.io/PyCosmoMF/user_guide.html)** — installation and a guided introduction.
- **[API reference](https://kerwanntep.github.io/PyCosmoMF/api/modules.html)** — generated from the package docstrings.
- **[Tutorials](https://github.com/KerwannTEP/PyCosmoMF/tree/main/tutorials/)** — 8 comprehensive Jupyter notebooks.

## Features

- **Excursion-set barriers:** Press–Schechter, linear, Sheth–Tormen, and
  square-root with both redshift-z and present-day density conventions.
- **First-crossing distributions:** Press–Schechter, linear, Sheth–Tormen,
  square-root, and Barkana–Loeb prescriptions, with conditional and
  unconditional forms where supported; Warren, Jenkins, and Peacock
  unconditional fitting models. All support both redshift-z and present-day
  density conventions for conditional functions.
- **Collapsed mass fractions:** analytic/model-based calculations and a
  numerical Volterra integral-equation solver.
- **Halo formation times:** probability distributions of halo-formation
  redshifts and scale factors under Press–Schechter and Sheth–Tormen models.
- **Halo accretion rates:** analytic Press–Schechter, linear, Sheth–Tormen,
  and square-root models, plus rates computed from numerical Volterra
  first-crossing solutions.
- **Cosmology and density fluctuations:** Planck 2018-normalized
  Eisenstein–Hu (1998) no-wiggle power spectrum with redshift-dependent
  variance ``sigma(R, z)``, growth factors, and Planck 2018 and Yoshida 
  et al. (2003) cosmology presets, as well as a Planck 2018 CAMB-inspired density fluctuation fit.
- **Direct CAMB power spectra:** optional `CAMBPowerSpectrum` provider that
  computes and integrates the linear matter power spectrum with CAMB.
- **Halo mass functions:** linear, Press–Schechter, Sheth–Tormen,
  square-root, and Barkana–Loeb (conditional only), and unconditional Warren, Jenkins, and
  Peacock fitting models, with support for conditional and progenitor/halo-partitioning functions.

## Requirements

- Python >= 3.10
- NumPy >= 1.24
- SciPy >= 1.10

## Installation

Install the published package from PyPI:

```bash
python -m pip install PyCosmoMF
```

To install from a source checkout in editable mode, see
[Development and testing](#development-and-testing).

To compute a power spectrum directly with CAMB, install the optional extra:

```bash
python -m pip install "PyCosmoMF[camb]"
```

CAMB includes a compiled native library. Python and the CAMB library must use
the same architecture. This matters on macOS when mixing x86_64 and Apple
Silicon (arm64) Python environments. Check the active Python architecture with:

```bash
python -c "import sys, platform; print(sys.executable, platform.machine())"
```

If CAMB reports an incompatible architecture when imported, install CAMB into
an environment whose architecture matches Python, or use a Python interpreter
matching the installed CAMB library. For example, on Apple Silicon with an
ARM64 Homebrew Python:

```bash
arch -arm64 /opt/homebrew/bin/python3 -m venv .venv-arm64
.venv-arm64/bin/python -m pip install -e ".[dev,camb]"
.venv-arm64/bin/python -c "import sys, platform, camb; print(sys.executable, platform.machine(), camb.__version__)"
```

Select that environment's interpreter in your editor and use it to run CAMB
tests. The CAMB-specific tests check ``sigma(8/h)`` against ``sigma8`` and
compare ``dsigma_dR`` with finite differences across a range of radii:

```bash
.venv-arm64/bin/python -m pytest -q -rs tests/test_density.py -k camb
```

These integration tests skip when CAMB cannot be loaded, including when its
binary architecture does not match Python. The rest of the test suite does
not require CAMB.

## Getting started

The default density-fluctuation provider is the Eisenstein–Hu (1998)
no-wiggle power spectrum normalized to Planck 2018 parameters. The smoothing
radius is comoving and measured in Mpc. Compute ``sigma(R, z)`` at the present 
day or at any redshift:

```python
from pycosmomf.density import sigma_density

# At present day (z=0)
radius = 8.0
sigma_z0 = sigma_density(radius)
print(f"sigma({radius} Mpc, z=0) = {sigma_z0:.4f}")

# At higher redshift
z = 2.0
sigma_z = sigma_density(radius, z)
print(f"sigma({radius} Mpc, z={z}) = {sigma_z:.4f}")
```

Create a Press–Schechter halo mass function and evaluate its unconditional
differential abundance. By default it uses the Planck 2018 Eisenstein–Hu
power spectrum; the returned abundance is in ``Mpc^-3 Msun^-1``:

```python
from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

mass_function = PressSchechterHaloMassFunction()
mass = 1.0e12  # Msun

dndM = mass_function.dndM_unconditional(mass)
print(f"dn/dM = {dndM:.4e} Mpc^-3 Msun^-1")
```

Unconditional Warren, Jenkins, and Peacock fitting mass functions are also
available. They use the same power-spectrum interface:

```python
from pycosmomf.halo_mass_functions import (
    JenkinsHaloMassFunction,
    PeacockHaloMassFunction,
    WarrenHaloMassFunction,
)

mass = 1.0e12  # Msun
for model in (
    WarrenHaloMassFunction(),
    JenkinsHaloMassFunction(),
    PeacockHaloMassFunction(),
):
    print(model.dndM_unconditional(mass))
```

For a conditional halo-mass function, provide the halo mass, the region mass, and the linearly extrapolated overdensity:

```python
halo_mass = 1.0e10  # Msun
region_mass = 1.0e12  # Msun
delta0 = 0.2

dndM_conditional = mass_function.dndM_conditional(
    halo_mass,
    region_mass,
    delta0,
)
print(f"conditional dn/dM = {dndM_conditional:.4e} Mpc^-3 Msun^-1")
```

### Present-day density convention

Barriers and first-crossing distributions support two density conventions:

1. **Redshift-z convention** (default): Uses the density variance ``S(z)`` and 
   overdensity ``delta(z)`` at redshift z. Functions like `barrier(S)`, 
   `f(S, S0, delta0)`, and `fcoll(S, S0, delta0)` operate in this convention.

2. **Present-day convention**: Uses present-day density variance ``S(z=0)`` and 
   present-day overdensity ``delta(z=0)`` extrapolated linearly to any redshift. 
   This is accessible via functions with a `_0` suffix, such as `barrier_z()`, 
   `f_0()`, and `fcoll_0()`, which accept present-day variance and overdensity 
   along with a redshift parameter.

The two conventions are mathematically equivalent but differ in parameterization.
Use the present-day convention when working with observations or simulations that
provide present-day density measurements. Example:

```python
from pycosmomf.barriers import PressSchechterBarrier
from pycosmomf.constants.cosmology import PLANCK2018

barrier = PressSchechterBarrier()

# Redshift-z convention: variance S(z) at some redshift z
S_z = 10.0
z = 2.0
B_z = barrier.barrier(S_z)  # In redshift-z convention

# Present-day convention: use present-day S(z=0) with redshift parameter
D = PLANCK2018.growth_factor(z)
S_0 = S_z/D**2  # Present-day variance
B_0 = barrier.barrier_z(S_0, z=z)  # In present-day convention
```

For conditional functions, the present-day convention allows specifying overdensities
as present-day values:

```python
from pycosmomf.crossing_laws import PressSchechterFunction
from pycosmomf.constants.cosmology import PLANCK2018

func = PressSchechterFunction()
z = 2.0
D = PLANCK2018.growth_factor(z)

# Present-day convention: use present-day S(z=0) with redshift parameter
S_0, S0_0, delta0_0 = 8.0, 6.0, 0.2
f_0 = func.f_0(S_0, S0_0, delta0_0, z=z)
fcoll_0 = func.fcoll_0(S_0, S0_0, delta0_0, z=z)

# Equivalent using redshift-z convention: rescale using D(z)
S_z = S_0 * D**2
S0_z = S0_0 * D**2
delta0_z = delta0_0 * D
f_z = func.f(S_z, S0_z, delta0_z)
fcoll_z = func.fcoll(S_z, S0_z, delta0_z)
```

For progenitor and halo-partitioning calculations, several mass-function classes
support a two-barrier function that computes the number of halos of mass M₂ at
redshift z₂ that partition a halo of mass M₁ at redshift z₁:

```python
# Progenitor mass function for M1 at z1 partitioned by M2 at z2
M1 = 1.0e12  # Msun (halo at later time)
z1 = 0.0     # redshift of M1
M2 = 1.0e11  # Msun (progenitor mass)
z2 = 5.0     # redshift of progenitors

dndM_progenitors = mass_function.dNdM_progenitors(M2, z2, M1, z1)
print(f"progenitor dn/dM = {dndM_progenitors:.4e} Msun^-1")
```

This function is available for Press–Schechter, linear, Sheth–Tormen, and 
square-root models, and can be used for studying merger trees and halo 
assembly histories.

To use the Eisenstein–Hu power spectrum with another cosmology, pass it to
the halo-mass-function class. For example, the package includes a Yoshida
et al. (2003) preset:

```python
from pycosmomf.constants import YOSHIDA2003
from pycosmomf.density import EH98PowerSpectrum
from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

power = EH98PowerSpectrum(YOSHIDA2003)
mass_function = PressSchechterHaloMassFunction(power=power)
```

For more worked examples, see the
[user guide](https://kerwanntep.github.io/PyCosmoMF/user_guide.html).

## Included modeling capabilities

The library is organized around the following core modules (full details in the
[API reference](https://kerwanntep.github.io/PyCosmoMF/api/modules.html)):

- `pycosmomf.barriers` — excursion-set barriers and derivatives.
- `pycosmomf.crossing_laws` — first-crossing distributions and collapsed fractions.
- `pycosmomf.halo_accretion_rate` — analytic and Volterra halo accretion rates.
- `pycosmomf.halo_formation_times` — halo-formation time distributions.
- `pycosmomf.halo_mass_functions` — unconditional and conditional halo mass functions.
- `pycosmomf.density` — variance and growth-factor utilities.
- `pycosmomf.constants` — cosmology presets and numerical constants.
- `pycosmomf.utils` — auxiliary numerical helpers including the Volterra solver.

## Examples

Runnable scripts are organized by topic in [examples/](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/):

- [Collapsed fractions](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/fcoll/)
- [Halo formation times](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/halo_formation_times/)
- [Halo accretion rates](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/halo_accretion_rate/)
- [Halo mass functions](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/halo_mass_functions/)
- [Density variance](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/sigma/)
- [Volterra solver](https://github.com/KerwannTEP/PyCosmoMF/tree/main/examples/volterra/)

### Barkana & Loeb Figure 4

The
[barkana_loeb_fig_4.py](https://github.com/KerwannTEP/PyCosmoMF/blob/main/examples/halo_mass_functions/barkana_loeb_fig_4.py)
example plots the Lambda-CDM and RSI halo-count predictions together for a
1 Mpc simulation box. It includes the cosmic-mean Sheth–Tormen, extended
Press–Schechter, Barkana–Loeb hybrid, extended Sheth–Tormen, and numerical
Volterra solution for the Sheth–Tormen barrier, alongside the simulation
points. The Volterra calculation is parallelized over redshift using
`ProcessPoolExecutor`.

The figure is saved as `fig4_lcdm_rsi.png` in the current working directory.
The RSI model uses Yoshida et al. (2003) parameters with the package's
Eisenstein–Hu no-wiggle transfer function, so its predictions are an
approximation to the paper's original transfer-function calculation.

### Comparing unconditional mass functions

The script
[compare_unconditional_mass_functions.py](https://github.com/KerwannTEP/PyCosmoMF/blob/main/examples/halo_mass_functions/compare_unconditional_mass_functions.py)
compares PyCosmoMF's Press–Schechter and Sheth–Tormen mass functions with
the corresponding `PS` and `SMT` fits in the separate
[`hmf`](https://github.com/halomod/hmf) package. It generates figures at
redshifts 0, 5, 10, 15, 20, 25, and 30. Each figure also includes PyCosmoMF
curves calculated with the supplied Planck 2018 CAMB fit to ``sigma(R)``.

In [`hmf`](https://github.com/halomod/hmf), the fitting function is exposed as `fsigma` and denoted
$f(\sigma)$. It is related to PyCosmoMF's first-crossing
function $f_p(\sigma)$ by

$f(\sigma) = 2\sigma^2 f_p(\sigma).$

These conventions are detailed in Section 2 of
[arXiv:0803.1954](https://arxiv.org/pdf/0803.1954).

From the repository root, install the package and the comparison-only
dependencies, then run the script:
```bash
python -m pip install -e .
python -m pip install hmf matplotlib
python examples/halo_mass_functions/compare_unconditional_mass_functions.py
```

The figures are saved beside the script as
`compare_unconditional_hmf.png` and
`compare_unconditional_sheth_tormen_hmf.png`. The `hmf` package is used only
by this example and is not a core PyCosmoMF dependency.

## Development and testing

Clone the repository and install the package with development dependencies:

```bash
git clone https://github.com/KerwannTEP/PyCosmoMF.git
cd PyCosmoMF
python -m pip install -e ".[dev]"
python -m pytest
```

The documentation is built and deployed to
[GitHub Pages](https://kerwanntep.github.io/PyCosmoMF/) automatically on every
push to `main`. To build it locally with Sphinx:

```bash
python -m pip install sphinx sphinx-rtd-theme
sphinx-build -W -b html docs docs/_build/html
```

The generated HTML is written to `docs/_build/html/` and can be opened in a
browser with `docs/_build/html/index.html`.

## License

PyCosmoMF is distributed under the terms specified in [LICENSE](https://github.com/KerwannTEP/PyCosmoMF/blob/main/LICENSE).