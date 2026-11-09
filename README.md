# PyCosmoMF

[![Tests](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/tests.yml/badge.svg)](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/tests.yml)

**PyCosmoMF** is a Python package for cosmological halo mass functions and
excursion-set theory. It provides analytic and numerical tools to study
dark-matter halo formation.

For installation and a guided introduction, see the [user guide](docs/user_guide.rst).
The API reference is generated from the package documentation; its Sphinx
source index is [modules.rst](docs/api/modules.rst). To view the rendered
documentation, build it locally using the instructions below.

## Features

- **Excursion-set barriers:** Press–Schechter, linear, Sheth–Tormen, and
  square-root.
- **First-crossing distributions:** Press–Schechter, linear, Sheth–Tormen,
  square-root, and Barkana–Loeb prescriptions, with conditional and
  unconditional forms where supported.
- **Collapsed mass fractions:** analytic/model-based calculations and a
  numerical Volterra integral-equation solver.
- **Cosmology and density fluctuations:** Planck 2018-normalized
  Eisenstein–Hu (1998) no-wiggle power spectrum, growth factors, and
  Planck 2018 and Yoshida 2003 cosmology presets.
- **Halo mass functions:** linear, Press–Schechter, Sheth–Tormen,
  square-root, and Barkana–Loeb. Barkana–Loeb currently provides a
  conditional mass function only.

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
[Development](#development).

## Getting started

The default density-fluctuation provider is the Eisenstein–Hu (1998)
no-wiggle power spectrum normalized to Planck 2018 parameters. The smoothing
radius is comoving and measured in Mpc:

```python
from pycosmomf.density import sigma_density

radius = 8.0
sigma = sigma_density(radius)
print(f"sigma({radius} Mpc) = {sigma:.4f}")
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

For a conditional mass function, provide the halo mass, conditioning-region
mass, and linearly extrapolated overdensity:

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

## Examples

Runnable scripts are organized by topic in [examples/](examples/):

- [Collapsed fractions](examples/fcoll/)
- [Halo mass functions](examples/halo_mass_functions/)
- [Density variance](examples/sigma/)
- [Volterra solver](examples/volterra/)

## Development

Clone the repository and install the package with development dependencies:

```bash
git clone https://github.com/KerwannTEP/PyCosmoMF.git
cd PyCosmoMF
python -m pip install -e ".[dev]"
```

Run the test suite from the repository root:

```bash
python -m pytest
```

Install Sphinx and its theme, then build the documentation locally:

```bash
python -m pip install sphinx sphinx-rtd-theme
sphinx-build -W -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html` in a browser. The documentation
sources are in [docs/](docs/). It can also be access via [GitHub Pages](https://kerwanntep.github.io/PyCosmoMF/).

## License

PyCosmoMF is distributed under the terms specified in [LICENSE](LICENSE).
