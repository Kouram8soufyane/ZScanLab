
import numpy as np


def calculate_n2(delta_phi, wavelength, intensity, effective_length):
    """
    Calculate the nonlinear refractive index n2.

    Parameters
    ----------
    delta_phi : float
        On-axis nonlinear phase shift in radians.
    wavelength : float
        Laser wavelength in metres.
    intensity : float
        On-axis peak intensity in W/m^2.
    effective_length : float
        Effective sample length in metres.

    Returns
    -------
    float
        Nonlinear refractive index in m^2/W.
    """

    if wavelength <= 0 or intensity <= 0 or effective_length <= 0:
        raise ValueError("Physical parameters must be positive.")

    n2 = (
        delta_phi * wavelength
        / (2 * np.pi * intensity * effective_length)
    )

    return n2
                         
