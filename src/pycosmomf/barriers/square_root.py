import numpy as np

from dataclasses import dataclass

from ..constants.cosmology import PLANCK2018, Cosmology
from ..constants.numerical import DELTA_C


@dataclass(frozen=True)
class SquareRootBarrier:
    """
    Square-root excursion-set barrier (Giocoli et al. 2007),
    ``B(S) = sqrt(q) * delta_c + beta * sqrt(S)``.

    Parameters
    ----------
    q : float, default=0.55
        Parameter controlling the constant barrier contribution.
    beta : float, default=0.5
        Amplitude of the square-root term.
    delta_c : float, default=DELTA_C
        Critical overdensity.
    """

    q: float = 0.55
    beta: float = 0.5
    delta_c: float = DELTA_C

    def __call__(self, S):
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
        
        return np.sqrt(self.q)*self.delta_c + self.beta * S**0.5
    
    barrier = __call__

    def derivative(self, S):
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
        return 0.5 * self.beta * S**(-0.5)

    def second_derivative(self, S):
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
        return -0.25 * self.beta * S**(-1.5)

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
    
    def derivative_z_barrier_z(
        self,
        S: float,
        z: float,
        cosmology: Cosmology = PLANCK2018,
    ) -> float:
        """
        Return the derivative of the barrier with respect to ``z`` in the redshift-z convention.
                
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
            Barrier z-derivative at ``S`` and ``z``.
        """
        growth = cosmology.growth_factor(z)
        growth_gradient = cosmology.growth_factor_derivative(z)
        barrier = self.barrier(S * growth**2)
        barrier_gradient = self.derivative(S * growth**2)
        
        
        num = 2*S*growth_gradient*growth**2*barrier_gradient - barrier*growth_gradient
        den = growth**2

        return num / den