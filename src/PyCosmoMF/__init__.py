"""
PyCosmoMF: Cosmological mass functions and excursion-set theory.

Provides tools for:
- Excursion-set barriers.
- First-crossing distributions.
- Conditional and unconditional mass functions.
- Collapsed fractions.
- Cosmological density variance calculations.
"""

from .barriers import *
from .crossing_laws import *
from .fcoll import *
from .mass_functions import *
from .density import *
from .utils import *
from .constants import *

__version__ = "0.1.0"