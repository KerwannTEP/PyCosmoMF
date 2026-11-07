
import numpy as np
from scipy.special import erfc


def sigma_density(R: float) -> float:
    """
    RMS density fluctuation sigma(R) as a function of smoothing radius R.
    This is a fit of sigma(R) as calculated by CAMB using the data from Planck2018EE+BAO+SN.
    The interval of validity is [0.2 ckpc, 10 cGpc].

    Parameters
    ----------
    R : float
        Smoothing radius. Must be strictly positive. In units of comoving Mpc.

    Returns
    -------
    float
        RMS density fluctuation.
    """

    if R <= 0.0:
        raise ValueError("R must be positive.")

    logR = np.log(R)

    return (
        logR * 0.12522821
        - 3.695586 * erfc(
            (logR - 3.5891697) * (-0.44718143)
        )
        + 0.10431014 * erfc(logR + 4.0730376)
        + 0.1571012 * erfc(logR + 8.748899)
        + 7.8797746
    ) * erfc((logR + 3.5455117) / 5.562777)
