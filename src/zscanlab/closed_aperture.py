
import numpy as np


def closed_aperture(z, z0, zR, delta_phi):
    """
    Calculate the normalized closed-aperture Z-scan transmission.

    Parameters
    ----------
    z : array
        Sample positions.
    z0 : float
        Beam waist position.
    zR : float
        Rayleigh length.
    delta_phi : float
        On-axis nonlinear phase shift.

    Returns
    -------
    numpy.ndarray
        Normalized transmission.
    """

    z = np.asarray(z, dtype=float)

    x = (z - z0) / zR

    transmission = 1 + (
        4 * delta_phi * x /
        ((1 + x**2) * (9 + x**2))
    )

    return transmission
  
