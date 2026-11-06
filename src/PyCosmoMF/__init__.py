"""
PyCosmoMF: Cosmological mass functions and excursion-set theory.

Provides tools for:
- Excursion-set barriers.
- First-crossing distributions and collapsed mass fractions.
- Conditional and unconditional mass functions.
- Cosmological density variance calculations.
"""

from . import barriers
from . import crossing_laws
from . import mass_functions
from . import density
from . import utils
from . import constants

__version__ = "0.1.0"

__all__ = [
    "barriers",
    "crossing_laws",
    "mass_functions",
    "density",
    "utils",
    "constants",
]