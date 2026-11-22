"""
PyCosmoMF: Cosmological mass functions and excursion-set theory.

Provides tools for:
- Excursion-set barriers.
- First-crossing distributions and collapsed mass fractions.
- Cosmological density variance calculations.
- Halo formation times.
- Halo accretion rates.
"""

from . import barriers
from . import crossing_laws
from . import halo_mass_functions
from . import halo_accretion_rate
from . import halo_formation_times
from . import density
from . import utils
from . import constants

__version__ = "0.1.0"

__all__ = [
    "barriers",
    "crossing_laws",
    "halo_mass_functions",
    "halo_accretion_rate",
    "halo_formation_times",
    "density",
    "utils",
    "constants",
]