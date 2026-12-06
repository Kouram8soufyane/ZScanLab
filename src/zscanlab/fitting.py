
import numpy as np
from scipy.optimize import curve_fit

from .open_aperture import open_aperture
from .closed_aperture import closed_aperture


def fit_open_aperture(z, transmission):
    """
    Fit an open-aperture Z-scan experimental curve.

    Returns
    -------
    parameters : dict
        Fitted z0, zR and q0 values.
    covariance : ndarray
        Parameter covariance matrix.
    """

    z = np.asarray(z, dtype=float)
    transmission = np.asarray(transmission, dtype=float)

    if z.shape != transmission.shape:
        raise ValueError("Input arrays must have the same shape.")

    if len(z) < 4:
        raise ValueError("At least four data points are required.")

    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(transmission)):
        raise ValueError("Data must contain finite values.")

    span = np.ptp(z)

    if span <= 0:
        raise ValueError("Sample positions must not all be identical.")

    z0_guess = z[np.argmin(transmission)]
    zr_guess = span / 10

    q0_guess = 2 * np.sqrt(2) * (
        1 - np.min(transmission)
    )

    initial_guess = [z0_guess, zr_guess, q0_guess]

    parameters, covariance = curve_fit(
        open_aperture,
        z,
        transmission,
        p0=initial_guess,
        bounds=(
            [np.min(z), 1e-12, -np.inf],
            [np.max(z), np.inf, np.inf]
        ),
        maxfev=20000
    )

    results = {
        "z0": parameters[0],
        "zR": parameters[1],
        "q0": parameters[2]
    }

    return results, covariance
  
