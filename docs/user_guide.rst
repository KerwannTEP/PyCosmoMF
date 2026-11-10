User guide
==========

This guide covers the current capabilities of PyCosmoMF, including installation,
cosmology setup, density-variance utilities, conditional and unconditional mass
functions, and numerical barrier-crossing calculations.

PyCosmoMF is a Python package for cosmological halo mass functions and
excursion-set theory. It provides analytic and numerical tools for studying
structure formation and collapsed fractions in a cosmological context.

Installation
------------

Install the published package with pip:

.. code-block:: console

   python -m pip install PyCosmoMF

To work from a local checkout, install it in editable mode:

.. code-block:: console

   git clone https://github.com/KerwannTEP/PyCosmoMF.git
   cd PyCosmoMF
   python -m pip install -e .

The project currently targets Python 3.10+ and depends on NumPy and SciPy.

Choosing a cosmology
--------------------

The package uses the Eisenstein–Hu (1998) no-wiggle power spectrum with Planck
2018 parameters by default. ``sigma_density(R)`` and
``dsigma_density_dR(R)`` evaluate that default provider. All density providers
use comoving radii in Mpc.

To switch to a different cosmology, create an ``EH98PowerSpectrum`` using the
relevant ``Cosmology`` object and pass it as the ``power`` argument when
constructing a mass-function model.

.. code-block:: python

   from pycosmomf.constants import YOSHIDA2003
   from pycosmomf.density import EH98PowerSpectrum

   power = EH98PowerSpectrum(YOSHIDA2003)

This keeps the cosmology consistent between the density-variance calculation and
the halo-mass-function model.

The package also includes a Planck 2018 CAMB-inspired variance fit, exposed as
``PLANCK2018_CAMB_SIGMA_FIT``. Its ``sigma(R)`` and ``dsigma_dR(R)`` methods are
available for direct use when a fitted ``sigma(R)`` is desired.

.. code-block:: python

   from pycosmomf.density import PLANCK2018_CAMB_SIGMA_FIT

   sigma = PLANCK2018_CAMB_SIGMA_FIT.sigma(8.0)
   derivative = PLANCK2018_CAMB_SIGMA_FIT.dsigma_dR(8.0)

For a power spectrum computed directly with CAMB, install the optional extra
and construct ``CAMBPowerSpectrum``. It precomputes the redshift-zero linear
spectrum, converts it to Mpc units, and normalizes it to the supplied
cosmology's ``sigma8``:

.. code-block:: console

   python -m pip install "PyCosmoMF[camb]"

CAMB includes a compiled native library, so the Python interpreter and CAMB
binary must have matching architectures. This can matter on macOS when
switching between x86\_64 and Apple Silicon (arm64) environments. Check the
active interpreter with:

.. code-block:: console

   python -c "import sys, platform; print(sys.executable, platform.machine())"

If importing CAMB reports an incompatible architecture, use a Python
environment matching the installed CAMB binary or reinstall CAMB into the
environment used by the interpreter. For example, on Apple Silicon with an
ARM64 Homebrew Python:

.. code-block:: console

   arch -arm64 /opt/homebrew/bin/python3 -m venv .venv-arm64
   .venv-arm64/bin/python -m pip install -e ".[dev,camb]"
   .venv-arm64/bin/python -c "import sys, platform, camb; print(sys.executable, platform.machine(), camb.__version__)"

.. code-block:: python

   from pycosmomf.density import CAMBPowerSpectrum

   power = CAMBPowerSpectrum()
   sigma = power.sigma(8.0)
   derivative = power.dsigma_dR(8.0)

With CAMB importable, the CAMB-specific tests verify ``sigma(8/h)`` against
``sigma8`` and compare ``dsigma_dR`` to finite differences over a range of
radii. Run them using the same interpreter that has the working CAMB install:

.. code-block:: console

   .venv-arm64/bin/python -m pytest -q -rs tests/test_density.py -k camb

These integration tests skip if CAMB cannot be loaded (for example, because
its binary architecture does not match Python); the remaining test suite does
not require CAMB.

Density variance and growth factor
----------------------------------

The default density-variance provider can be accessed directly:

.. code-block:: python

   from pycosmomf.density import sigma_density

   radius = 8.0
   sigma = sigma_density(radius)
   print(f"sigma({radius} Mpc) = {sigma:.4f}")

The density module also exposes a linear growth-factor helper:

.. code-block:: python

   from pycosmomf.density import growth_factor

   D = growth_factor(1.0)
   print(D)

Unconditional halo mass function
--------------------------------

The following example evaluates the Press–Schechter differential halo mass
function at a mass of :math:`10^{12}\,M_\odot` using the default Planck 2018
Eisenstein–Hu power provider:

.. code-block:: python

   from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

   mass_function = PressSchechterHaloMassFunction()
   mass = 1.0e12  # Msun

   abundance = mass_function.dndM_unconditional(mass)
   print(abundance)  # Mpc^-3 Msun^-1

To calculate the abundance with the Yoshida cosmology defined above, pass the
``power`` provider when constructing the mass-function object:

.. code-block:: python

   mass_function = PressSchechterHaloMassFunction(power=power)
   abundance = mass_function.dndM_unconditional(1.0e12)

The package currently includes the following mass-function classes:

* ``LinearHaloMassFunction``
* ``PressSchechterHaloMassFunction``
* ``ShethTormenHaloMassFunction``
* ``SquareRootHaloMassFunction``
* ``BarkanaHaloMassFunction``
* ``WarrenHaloMassFunction``
* ``JenkinsHaloMassFunction``
* ``PeacockHaloMassFunction``

The Warren, Jenkins, and Peacock classes implement unconditional fitting
models. They accept the same ``power`` provider used by the other mass-
function classes:

.. code-block:: python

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
       abundance = model.dndM_unconditional(mass)
       print(abundance)  # Mpc^-3 Msun^-1

The Barkana–Loeb implementation currently focuses on conditional mass functions.

Conditional halo mass function
------------------------------

A conditional mass function describes the abundance of halos inside a larger
conditioning region. Provide the halo mass ``M``, the conditioning-region mass
``M0``, and the region's linearly extrapolated overdensity ``delta0``:

.. code-block:: python

   from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

   mass_function = PressSchechterHaloMassFunction()
   halo_mass = 1.0e10  # Msun
   region_mass = 1.0e12  # Msun
   delta0 = 0.2

   conditional_abundance = mass_function.dndM_conditional(
       halo_mass,
       region_mass,
       delta0,
   )

This returns a number density per unit mass in ``Mpc^-3 Msun^-1``. For the
standard excursion-set interpretation, the halo mass is typically chosen to be
smaller than the conditioning-region mass.

First-crossing distributions and collapsed fractions
----------------------------------------------------

The ``pycosmomf.crossing_laws`` module includes first-crossing distributions
and collapsed-fraction calculations for linear, Press–Schechter,
Sheth–Tormen, and square-root barriers. It also provides the Barkana–Loeb
conditional prescription and unconditional Warren, Jenkins, and Peacock
fitting models. The fitting models expose ``f_unconditional(S)`` and
``fcoll_unconditional(S)`` and can be used independently of the
halo-mass-function classes.

.. code-block:: python

   from pycosmomf.crossing_laws import PressSchechterFunction

   distribution = PressSchechterFunction()
   f = distribution.f(10.0, 8.0, 0.2)
   F = distribution.fcoll(10.0, 8.0, 0.2)

The Volterra solver in ``pycosmomf.utils`` provides a numerical way to solve the
corresponding barrier-crossing problem for a given barrier model.

Barriers and excursion-set models
---------------------------------

The barrier models are organized in ``pycosmomf.barriers`` and include:

* ``LinearBarrier``
* ``PressSchechterBarrier``
* ``ShethTormenBarrier``
* ``SquareRootBarrier``

These models are used by the first-crossing and Volterra-based calculations to
represent the absorbing barrier in excursion-set theory.

Comparison with the ``hmf`` package
-----------------------------------

The repository includes a comparison example that plots PyCosmoMF's
unconditional Press–Schechter and Sheth–Tormen mass functions against the
``PS`` and ``SMT`` fits in the separate `hmf <https://github.com/halomod/hmf>`_
package. It generates curves at redshifts 0, 5, 10, 15, 20, 25, and 30, and
includes PyCosmoMF curves computed with the Planck 2018 CAMB fit to
``sigma(R)``.

In ``hmf``, the fitting function is exposed as ``fsigma`` and denoted
:math:`f(\sigma)`. It is related to PyCosmoMF's first-crossing function
:math:`f_p(\sigma)` by

.. math::

   f(\sigma) = 2\sigma^2 f_p(\sigma).

These conventions are detailed in Section 2 of
`arXiv:0803.1954 <https://arxiv.org/pdf/0803.1954>`_. See the
`hmf FittingFunction API <https://hmf.readthedocs.io/en/latest/_autosummary/fitting_functions/hmf.mass_function.fitting_functions.FittingFunction.html>`_
for the definition of ``fsigma``.

From the repository root, install PyCosmoMF and the comparison-only
dependencies, then run the script:

.. code-block:: console

   python -m pip install -e .
   python -m pip install hmf matplotlib
   python examples/halo_mass_functions/compare_unconditional_mass_functions.py

The resulting figures are saved next to the script as
``compare_unconditional_hmf.png`` and
``compare_unconditional_sheth_tormen_hmf.png``. The ``hmf`` package is used
only by this example and is not a core PyCosmoMF dependency.

Examples and API reference
--------------------------

Runnable scripts illustrating collapsed fractions, halo mass functions,
density variance, and Volterra solutions are stored in the repository's
``examples/`` directory:

* ``examples/fcoll/``
* ``examples/halo_mass_functions/``
* ``examples/sigma/``
* ``examples/volterra/``

The ``examples/halo_mass_functions/barkana_loeb_fig_4.py`` script plots the
Lambda-CDM and RSI halo-count predictions together for a 1 Mpc simulation box.
It includes the cosmic-mean Sheth–Tormen, extended Press–Schechter,
Barkana–Loeb hybrid, extended Sheth–Tormen, and numerical Volterra solution
for the Sheth–Tormen barrier, alongside the simulation points. The Volterra
calculation is parallelized over redshift using ``ProcessPoolExecutor``.

The figure is saved as ``fig4_lcdm_rsi.png`` in the current working
directory. The RSI model uses Yoshida et al. (2003) parameters with the
package's Eisenstein–Hu no-wiggle transfer function, so its predictions
approximate rather than exactly reproduce the paper's original transfer-
function calculation.

See the :doc:`API reference <api/modules>` for the package modules and their
classes, functions, and documented interfaces.

Development and testing
------------------------

Install development dependencies and run the test suite from the repository
root:

.. code-block:: console

   git clone https://github.com/KerwannTEP/PyCosmoMF.git
   cd PyCosmoMF
   python -m pip install -e ".[dev]"
   python -m pytest

Build the documentation locally with Sphinx:

.. code-block:: console

   python -m pip install sphinx sphinx-rtd-theme
   sphinx-build -W -b html docs docs/_build/html

The generated HTML is written to ``docs/_build/html/``.
