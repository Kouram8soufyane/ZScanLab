
import numpy as np


def closed_aperture(z, z0, zR, delta_phi):
    """
    Calculate normalized closed-aperture Z-scan transmission
    using the small-phase-shift approximation.
    """

    z = np.asarray(z, dtype=float)

    if zR <= 0:
        raise ValueError("Rayleigh length must be positive.")

    if not np.all(np.isfinite(z)):
        raise ValueError("Sample positions must be finite.")

    x = (z - z0) / zR

    transmission = 1 + (
        4 * delta_phi * x /
        ((1 + x**2) * (9 + x**2))
    )

    return transmission
    
