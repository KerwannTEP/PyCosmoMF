User guide
==========

This guide covers the current capabilities of PyCosmoMF, including installation,
cosmology setup, density-variance utilities, conditional and unconditional mass
functions, halo formation times and accretion rates, and numerical
barrier-crossing calculations.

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

The default density-variance provider can be accessed directly. The variance
can be evaluated at the present day (z=0) or at any redshift:

.. code-block:: python

   from pycosmomf.density import sigma_density

   # At the present day (z=0, default)
   radius = 8.0
   sigma_z0 = sigma_density(radius)
   print(f"sigma({radius} Mpc, z=0) = {sigma_z0:.4f}")

   # At higher redshift
   z = 2.0
   sigma_z = sigma_density(radius, z)
   print(f"sigma({radius} Mpc, z={z}) = {sigma_z:.4f}")

The variance derivative :math:`d\sigma/dR` is also available at any redshift:

.. code-block:: python

   from pycosmomf.density import dsigma_density_dR

   dsigma_dR = dsigma_density_dR(radius, z)
   print(f"dsigma/dR({radius} Mpc, z={z}) = {dsigma_dR:.4f}")

The density module also exposes a linear growth-factor helper:

.. code-block:: python

   from pycosmomf.density import growth_factor

   D = growth_factor(1.0)
   print(D)

**Planck 2018 CAMB fit**

For applications requiring a faster analytic fit to the Planck 2018 CAMB power
spectrum, the package includes ``PLANCK2018_CAMB_SIGMA_FIT``. This fit is valid
over comoving radii from 1 ckpc to 10 cGpc and uses an analytic formula
calibrated directly to CAMB outputs:

.. code-block:: python

   from pycosmomf.density import PLANCK2018_CAMB_SIGMA_FIT

   sigma = PLANCK2018_CAMB_SIGMA_FIT.sigma(8.0)       # At z=0
   dsigma_dR = PLANCK2018_CAMB_SIGMA_FIT.dsigma_dR(8.0)

   # At higher redshift
   sigma_z = PLANCK2018_CAMB_SIGMA_FIT.sigma(8.0, z=2.0)
   dsigma_dR_z = PLANCK2018_CAMB_SIGMA_FIT.dsigma_dR(8.0, z=2.0)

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

Progenitor and halo-partitioning mass function
-----------------------------------------------

For merger-tree and halo-assembly calculations, several mass-function classes
compute the number of halos of mass M₂ at redshift z₂ that partition a halo
of mass M₁ at a redshift z₁. This is the two-barrier excursion-set
crossing distribution. The Press–Schechter, linear, Sheth–Tormen, and
square-root models all support this via ``dNdM_progenitors()``:

.. code-block:: python

   from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

   mass_function = PressSchechterHaloMassFunction()
   M1 = 1.0e12  # Msun (halo at later time)
   z1 = 0.0     # redshift of M1
   M2 = 1.0e11  # Msun (progenitor mass)
   z2 = 5.0     # redshift of progenitors

   progenitor_abundance = mass_function.dNdM_progenitors(M2, z2, M1, z1)
   print(progenitor_abundance)  # Msun^-1

This function represents the number density per unit mass of progenitor halos.
It is closely related to the halo-formation-time distributions and is used to
study hierarchical structure assembly.

First-crossing distributions and collapsed fractions
----------------------------------------------------

The ``pycosmomf.crossing_laws`` module includes first-crossing distributions
and collapsed-fraction calculations for linear, Press–Schechter,
Sheth–Tormen, and square-root barriers. It also provides the Barkana–Loeb
conditional prescription and unconditional Warren, Jenkins, and Peacock
fitting models. The fitting models expose ``f_unconditional(S)`` and
``fcoll_unconditional(S)`` and can be used independently of the
halo-mass-function classes.

All barrier classes support both redshift-z and present-day density conventions.
The redshift-z methods use the convention at a specific redshift, while the
present-day methods (suffixed with ``_0``) accept present-day parameters:

.. code-block:: python

   from pycosmomf.crossing_laws import PressSchechterFunction
   from pycosmomf.constants.cosmology import PLANCK2018

   distribution = PressSchechterFunction()
   z = 2.0
   D = PLANCK2018.growth_factor(z)

   # Present-day convention: use present-day S(z=0) with redshift parameter
   S_0, S0_0, delta0_0 = 8.0, 6.0, 0.2
   f_present = distribution.f_0(S_0, S0_0, delta0_0, z=z)
   fcoll_present = distribution.fcoll_0(S_0, S0_0, delta0_0, z=z)

   # Equivalent using redshift-z convention: rescale using D(z)
   S_z = S_0 * D**2
   S0_z = S0_0 * D**2
   delta0_z = delta0_0 * D
   f_z = distribution.f(S_z, S0_z, delta0_z)
   fcoll_z = distribution.fcoll(S_z, S0_z, delta0_z)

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

Density conventions: redshift-z and present-day
------------------------------------------------

The package supports two mathematically equivalent density conventions for barriers
and first-crossing distributions:

**Redshift-z convention** (default)
   Uses the density variance :math:`S(z)` and overdensity :math:`\delta(z)` both
   evaluated at redshift z. All standard methods like ``barrier(S)``, ``f(S, S0, delta0)``,
   and ``fcoll(S, S0, delta0)`` use this convention.

**Present-day convention**
   Uses present-day density variance :math:`S(z=0)` and present-day overdensity
   :math:`\delta(z=0)` extrapolated linearly to any redshift. These are accessed
   via methods with a ``_0`` suffix: ``barrier_z(S, z)``, ``f_0(S, S0, delta0, z)``,
   ``fcoll_0(S, S0, delta0, z)``, and similar.

The two conventions are related through the linear growth factor :math:`D(z)`
(normalized to :math:`D(0) = 1`):

.. math::

   S(z) &= S(z=0) \cdot D(z)^2 \\
   \delta(z) &= \delta(z=0) \cdot D(z)

For barriers, the relationship is:

.. math::

   B_z(S) = \frac{B(S \cdot D(z)^2)}{D(z)}

For conditional first-crossing functions, it is:

.. math::

   f_0(S|S_0, \delta_0, z) = f(S \cdot D(z)^2 | S_0 \cdot D(z)^2, \delta_0 \cdot D(z))

**When to use each convention:**

- Use the **redshift-z convention** when working with simulations or measurements
  at a specific redshift, where both variance and overdensity are defined at that
  redshift.

- Use the **present-day convention** when working with observations or simulations
  that provide present-day density measurements, or when you prefer to parameterize
  initial conditions at z=0.

**Example: Comparing conventions**

.. code-block:: python

   from pycosmomf.barriers import PressSchechterBarrier
   from pycosmomf.crossing_laws import PressSchechterFunction
   from pycosmomf.constants.cosmology import PLANCK2018

   z = 2.0
   D = PLANCK2018.growth_factor(z)

   # ===== BARRIER EXAMPLE =====
   barrier = PressSchechterBarrier()

   # Present-day convention: use present-day S(z=0) with redshift
   S_0 = 8.0
   B_present_day = barrier.barrier_z(S_0, z=z)

   # Equivalent using redshift-z convention: rescale S using D(z)
   S_z = S_0 * D**2
   B_z_convention = barrier.barrier(S_z)

   # ===== CONDITIONAL FIRST-CROSSING EXAMPLE =====
   func = PressSchechterFunction()

   # Present-day convention: use present-day S(z=0), S0(z=0), delta0(z=0)
   S_0, S0_0, delta0_0 = 8.0, 6.0, 0.2
   f_0 = func.f_0(S_0, S0_0, delta0_0, z=z)

   # Equivalent using redshift-z convention: rescale using D(z)
   S_z = S_0 * D**2
   S0_z = S0_0 * D**2
   delta0_z = delta0_0 * D
   f_z = func.f(S_z, S0_z, delta0_z)

Halo formation times
--------------------

The ``pycosmomf.halo_formation_times`` module calculates the probability
distribution of halo-formation redshifts. It currently provides:

* ``PressSchechterHaloFormationTime``
* ``ShethTormenHaloFormationTime``

Each class computes the probability that a halo of mass M₁ at redshift z₁
formed at an earlier redshift z₂. The differential probability distribution
with respect to the scale factor is also available.

.. code-block:: python

   from pycosmomf.halo_formation_times import PressSchechterHaloFormationTime

   formation = PressSchechterHaloFormationTime()
   M1 = 1.0e12  # Msun
   z1 = 0.0  # present day
   z2 = 5.0  # formation redshift

   # Probability that M1 at z1 has a progenitor at a redshift greater than z2
   prob = formation.probability_formation(z2, M1, z1)

   # Differential probability with respect to scale factor
   a2 = 1.0 / (1.0 + z2)  # scale factor at formation
   a1 = 1.0 / (1.0 + z1)  # scale factor at z1
   diff_prob = formation.differential_probability_formation(a2, M1, a1)

Halo mass accretion rates
-------------------------

The ``pycosmomf.halo_accretion_rate`` module provides analytic accretion-rate
models for Press–Schechter, linear, Sheth–Tormen, and square-root barriers, as
well as ``VolterraHaloAccretionRate`` for rates derived from numerical
first-crossing solutions. The analytic models use the default Planck 2018
Eisenstein–Hu power spectrum unless another provider is passed as ``power``.

``halo_mass_accretion_rate(z1, M2)`` returns a fractional mass accretion rate
per unit :math:`\ln(a)`. Multiply by the cosmology's Hubble parameter in
``Myr^-1`` to express the rate per Myr:

.. code-block:: python

   from pycosmomf.barriers import ShethTormenBarrier
   from pycosmomf.halo_accretion_rate import (
       ShethTormenHaloAccretionRate,
       VolterraHaloAccretionRate,
   )

   z = 1.0
   mass = 1.0e12  # Msun

   analytic = ShethTormenHaloAccretionRate()
   rate_per_lna = analytic.halo_mass_accretion_rate(z, mass)
   rate_per_myr = rate_per_lna * analytic.cosmology.H_Myr(z)

   numerical = VolterraHaloAccretionRate(
       barrier=ShethTormenBarrier(),
       nbS=200,
   )
   numerical_rate_per_lna = numerical.halo_mass_accretion_rate(z, mass)

The Volterra calculation is numerical; check convergence by increasing
``nbS`` and varying ``gap_factors``. The
``examples/halo_accretion_rate/plot_accretion_rates.py`` script compares
analytic models with a Volterra calculation.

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

.. _tutorial-notebooks:

Tutorial notebooks
------------------

The `tutorials guide <https://github.com/KerwannTEP/PyCosmoMF/blob/main/tutorials/README.md>`_
links to the Jupyter notebooks and describes their contents. They cover density
fluctuations, unconditional and conditional halo mass functions, progenitors,
formation times, a complete workflow, and collapsed mass fractions.

To run them from a repository checkout, install PyCosmoMF as described above,
install Jupyter and Matplotlib, and start Jupyter from the repository root:

.. code-block:: console

   python -m pip install notebook matplotlib
   jupyter notebook tutorials/

Open a notebook and run its cells in order.

Examples and API reference
--------------------------

Runnable scripts illustrating collapsed fractions, halo mass functions,
halo formation times, halo accretion rates, density variance, and Volterra
solutions are stored in the repository's ``examples/`` directory:

* ``examples/fcoll/``
* ``examples/halo_formation_times/``
* ``examples/halo_accretion_rate/``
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
