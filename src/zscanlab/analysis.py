
import numpy as np

from .fitting import fit_open_aperture
from .open_aperture import open_aperture
from .closed_aperture import closed_aperture


def analyze_open_aperture(z, transmission):
    """
    Analyse experimental open-aperture Z-scan data.
    """

    parameters, covariance = fit_open_aperture(
        z, transmission
    )

    fitted_curve = open_aperture(
        z,
        parameters["z0"],
        parameters["zR"],
        parameters["q0"]
    )

    residuals = np.asarray(transmission) - fitted_curve

    return {
        "parameters": parameters,
        "fitted_curve": fitted_curve,
        "residuals": residuals,
        "covariance": covariance
    }


def analyze_closed_aperture(z, delta_phi):
    """
    Calculate the theoretical closed-aperture curve.
    """

    z = np.asarray(z, dtype=float)

    fitted_curve = closed_aperture(
        z,
        z0=0.0,
        zR=1.0,
        delta_phi=delta_phi
    )

    return fitted_curve
  
