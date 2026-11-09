User guide
==========

This guide covers installation, choosing a cosmology and power spectrum, and
evaluating conditional or unconditional halo mass functions.

Installation
------------

Install the published package with pip:

.. code-block:: console

   python -m pip install PyCosmoMF

To work from a source checkout, install the package in editable mode:

.. code-block:: console

   git clone https://github.com/KerwannTEP/PyCosmoMF.git
   cd PyCosmoMF
   python -m pip install -e .

Choosing a cosmology
--------------------

The halo-mass-function classes use the Planck 2018 density-fluctuation fit by
default. To use a different cosmology, create an ``EH98PowerSpectrum`` with
that cosmology and pass it as the ``power`` provider. For example, the
repository includes a Yoshida et al. (2003) preset:

.. code-block:: python

   from pycosmomf.constants import YOSHIDA2003
   from pycosmomf.density import EH98PowerSpectrum

   power = EH98PowerSpectrum(YOSHIDA2003)

The Planck fit and Eisenstein–Hu power spectrum use comoving radii in Mpc.
The custom power spectrum and the halo-mass-function object share the same
cosmology, so their mean matter density and variance calculations remain
consistent.

Unconditional halo mass function
--------------------------------

The following example evaluates the Press–Schechter differential halo mass
function at a mass of :math:`10^{12}\,M_\odot` using the default Planck 2018
power provider:

.. code-block:: python

   from pycosmomf.halo_mass_functions import PressSchechterHaloMassFunction

   mass_function = PressSchechterHaloMassFunction()
   mass = 1.0e12  # Msun

   abundance = mass_function.dndM_unconditional(mass)
   print(abundance)  # Mpc^-3 Msun^-1

To calculate the abundance with the Yoshida cosmology defined above, pass
``power`` when constructing the mass-function object:

.. code-block:: python

   mass_function = PressSchechterHaloMassFunction(power=power)
   abundance = mass_function.dndM_unconditional(1.0e12)

Other supported classes include ``LinearHaloMassFunction``,
``ShethTormenHaloMassFunction``, ``SquareRootHaloMassFunction``, and
``BarkanaHaloMassFunction``. The Barkana–Loeb implementation provides a
conditional mass function only.

Conditional halo mass function
------------------------------

A conditional mass function describes halo abundance within a larger
conditioning region. Provide the halo mass ``M``, conditioning-region mass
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

The result is a number density per unit mass in
``Mpc^-3 Msun^-1``. For the standard excursion-set interpretation, choose a
halo mass below the conditioning-region mass.

Examples and API reference
--------------------------

Runnable scripts illustrating collapsed fractions, halo mass functions,
density variance, and Volterra solutions are in the repository's
``examples/`` directory:

* ``examples/fcoll/``
* ``examples/halo_mass_functions/``
* ``examples/sigma/``
* ``examples/volterra/``

See the :doc:`API reference <api/modules>` for all package modules and their
documented classes and functions.
