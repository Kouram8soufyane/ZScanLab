
import numpy as np


def calculate_beta(q0, intensity, effective_length):
    """
    Calculate the two-photon absorption coefficient.

    Parameters
    ----------
    q0 : float
        On-axis nonlinear absorption parameter.
    intensity : float
        On-axis peak intensity in W/m^2.
    effective_length : float
        Effective sample length in metres.

    Returns
    -------
    float
        Beta in m/W.
    """

    if intensity <= 0 or effective_length <= 0:
        raise ValueError(
            "Intensity and effective length must be positive."
        )

    beta = (
        2 * np.sqrt(2) * q0
        / (intensity * effective_length)
    )

    return beta
  
