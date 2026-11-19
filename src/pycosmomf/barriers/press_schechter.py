from dataclasses import dataclass

from ..constants.cosmology import PLANCK2018, Cosmology
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class PressSchechterBarrier:
    """
    Constant Press-Schechter (Press & Schechter 1974) barrier,
    ``B(S) = delta_c``.

    Parameters
    ----------
    delta_c : float, default=DELTA_C
        Critical overdensity that sets the barrier height.
    """

    delta_c: float = DELTA_C

    def __call__(self, S=None):
        """Evaluate the constant barrier at variance ``S`` in the redshift-z convention.
        
        Parameters
        ----------
        S : float
            Density variance at redshift z ``S = S(z)``

        Returns
        -------
        float
            Barrier at ``S``.
        """
        return self.delta_c
    
    barrier = __call__

    def derivative(self, S=None):
        """Return the first derivative of the barrier with respect to ``S`` in the redshift-z convention.
                
        Parameters
        ----------
        S : float
            Density variance at redshift z ``S = S(z)``

        Returns
        -------
        float
            Barrier derivative at ``S``.
        """
        return 0.0

    def second_derivative(self, S=None):
        """Return the second derivative of the barrier with respect to ``S`` in the redshift-z convention.
                
        Parameters
        ----------
        S : float
            Density variance at redshift z ``S = S(z)``

        Returns
        -------
        float
            Barrier second derivative at ``S``.
        """
        return 0.0

    def barrier_z(
        self,
        S: float,
        z: float,
        cosmology: Cosmology = PLANCK2018,
    ) -> float:
        """
        Evaluate the barrier at redshift ``z`` in the present-day density convention.

        The variance is rescaled as ``S(z) = S(z=0) * D(z)**2`` and the barrier
        amplitude is expressed in the present-day density convention:
        ``B_z(S) = B(S * D(z)**2) / D(z)``.

        Parameters
        ----------
        S : float
            Present-day density variance ``S = S(z=0)``
        z : float
            Redshift.
        cosmology : Cosmology, default=PLANCK2018
            Cosmology used to evaluate the linear growth factor.

        Returns
        -------
        float
            Barrier at ``S`` and ``z``.
        """
        growth = cosmology.growth_factor(z)
        return self.barrier(S * growth**2) / growth