# PyCosmoMF

[![Tests](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/tests.yml/badge.svg)](https://github.com/KerwannTEP/PyCosmoMF/actions/workflows/tests.yml)

**PyCosmoMF** is a Python package for cosmological mass functions and excursion-set theory.

It provides tools to study the formation of dark matter haloes through analytical and numerical approaches, including excursion-set barriers, first-crossing distributions, and conditional and unconditional mass functions.

## Features

- **Excursion-set barriers**
  - Press–Schechter barrier
  - Linear barrier
  - Sheth–Tormen barrier
  - Square-root barrier

- **First-crossing distributions**
  - Press–Schechter, linear, Sheth–Tormen, square-root, and Barkana–Loeb models
  - Conditional and unconditional distributions
  - Numerical solutions using a Volterra integral-equation solver

- **Collapsed mass fractions**
  - Conditional and unconditional collapsed fractions
  - Model-based and numerical calculations

- **Cosmological density fluctuations**
  - Planck 2018 density-variance fit and Eisenstein–Hu power-spectrum implementation
  - Growth-factor calculations and radius–mass conversions
  - Planck 2018 and Yoshida 2003 cosmology presets

- **Mass functions**
  - Conditional and unconditional halo mass functions for a few model prescriptions

## Requirements

- Python >= 3.10
- NumPy >= 1.24
- SciPy >= 1.10

## Installation

PyCosmoMF can be installed directly from [PyPI](https://pypi.org/project/PyCosmoMF/) using pip:

```bash
pip install PyCosmoMF
```

Alternatively, use:

```bash
pip3 install PyCosmoMF
```

To upgrade to the latest version:

```bash
pip install --upgrade PyCosmoMF
```

To install a specific version:

```bash
pip install PyCosmoMF==0.1.0
```

### Importing the package

Once installed, import PyCosmoMF in Python:

```python
import pycosmomf
```

## Usage

### Density variance

The density variance can be evaluated as a function of the comoving smoothing radius \(R\), expressed in Mpc:

```python
from pycosmomf.density import sigma_density

R = 8.0  # Comoving radius in Mpc
sigma = sigma_density(R)

print(sigma)
```

### Excursion-set calculations

The package provides different barrier prescriptions and their associated first-crossing distributions.

For example, the Press–Schechter first-crossing distribution can be evaluated using:

```python
from pycosmomf.crossing_laws import PressSchechterFunction

crossing = PressSchechterFunction()

S = 10.0
S0 = 1.0
delta0 = 0.2

f = crossing.f(S, S0, delta0)
fcoll = crossing.fcoll(S, S0, delta0)

print("First-crossing distribution:", f)
print("Collapsed fraction:", fcoll)
```

Here, \(S\) denotes the variance of the density field and \(\delta_0\) the initial overdensity at variance \(S_0\).

## Development and testing

### Getting the source code

Clone the GitHub repository:

```bash
git clone https://github.com/KerwannTEP/PyCosmoMF.git
cd PyCosmoMF
```

### Installing development dependencies

Install the package in editable mode together with its development dependencies:

```bash
pip install -e ".[dev]"
```

This installs PyCosmoMF directly from the source code, allowing modifications to take effect without reinstalling the package.

### Running the tests

The test suite uses [pytest](https://docs.pytest.org/).

Run all tests from the repository root:

```bash
python -m pytest
```

For a more detailed output:

```bash
python -m pytest -v
```

To generate a code coverage report:

```bash
python -m pytest --cov=pycosmomf --cov-report=term-missing
```

### Continuous integration

PyCosmoMF uses [GitHub Actions](https://github.com/features/actions) to automatically run the test suite whenever changes are pushed to the repository or a pull request is opened.

The workflow installs the package and its development dependencies, executes the tests, and reports the results and code coverage.

The status of the latest test runs is displayed by the badge at the top of this README.

## Project structure

```text
PyCosmoMF/
├── .github/
│   └── workflows/
│       └── tests.yml
├── examples/
│   ├── fcoll/
│   ├── halo_mass_functions/
│   ├── sigma/
│   └── volterra/
├── src/
│   └── pycosmomf/
│       ├── barriers/
│       ├── constants/
│       ├── crossing_laws/
│       ├── density/
│       ├── halo_mass_functions/
│       └── utils/
├── tests/
├── LICENSE
├── README.md
└── pyproject.toml
```

## License

This project is distributed under the license specified in the [LICENSE](LICENSE) file.