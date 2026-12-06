
import numpy as np


def open_aperture(z, z0, zR, q0):
    """
    Calculate the simplified open-aperture Z-scan transmission.

    Parameters
    ----------
    z : array
        Sample positions.
    z0 : float
        Beam waist position.
    zR : float
        Rayleigh length.
    q0 : float
        Nonlinear absorption parameter.

    Returns
    -------
    numpy.ndarray
        Normalized transmission.
    """

    z = np.asarray(z, dtype=float)
    if zR <= 0:
    raise ValueError("Rayleigh length must be positive.")

    x = (z - z0) / zR

    transmission = 1 - (
        q0 / (2 * np.sqrt(2) * (1 + x**2))
    )

    return transmission
  
