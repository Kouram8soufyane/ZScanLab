
def fit_closed_aperture(z, transmission):
    """
    Fit a closed-aperture Z-scan curve.

    Returns
    -------
    results : dict
        Fitted z0, zR and delta_phi values.
    covariance : ndarray
        Parameter covariance matrix.
    """

    from .closed_aperture import closed_aperture

    z = np.asarray(z, dtype=float)
    transmission = np.asarray(transmission, dtype=float)

    if z.ndim != 1 or transmission.ndim != 1:
        raise ValueError("Inputs must be one-dimensional arrays.")

    if z.shape != transmission.shape:
        raise ValueError("Input arrays must have the same shape.")

    if len(z) < 4:
        raise ValueError("At least four data points are required.")

    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(transmission)):
        raise ValueError("Data must contain finite values.")

    span = np.ptp(z)

    if span <= 0:
        raise ValueError("Sample positions must not all be identical.")

    # Estimate the focal position from the peak and valley
    z_max = z[np.argmax(transmission)]
    z_min = z[np.argmin(transmission)]

    z0_guess = (z_max + z_min) / 2
    zr_guess = span / 10

    # Initial phase-shift estimate
    delta_phi_guess = 0.1

    initial_guess = [z0_guess, zr_guess, delta_phi_guess]

    parameters, covariance = curve_fit(
        closed_aperture,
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
        "delta_phi": parameters[2]
    }

    return results, covariance
    
