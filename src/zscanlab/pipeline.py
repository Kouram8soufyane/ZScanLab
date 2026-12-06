
import numpy as np

from .data_io import load_zscan_csv
from .fitting import (
    fit_open_aperture,
    fit_closed_aperture
)
from .open_aperture import open_aperture
from .closed_aperture import closed_aperture



def analyze_csv(filepath, mode="open", **csv_options):
    """
    Load experimental Z-scan data and fit the selected model.
    """

    if mode not in ("open", "closed"):
        raise ValueError(
            "Mode must be 'open' or 'closed'."
        )

    z, measured = load_zscan_csv(
        filepath, **csv_options
    )

    if mode == "open":
        parameters, covariance = fit_open_aperture(
            z, measured
        )
        fitted = open_aperture(z, **parameters)

    else:
        parameters, covariance = fit_closed_aperture(
            z, measured
        )
        fitted = closed_aperture(z, **parameters)

    residuals = measured - fitted

    return {
        "z": z,
        "measured": measured,
        "fitted": fitted,
        "residuals": residuals,
        "parameters": parameters,
        "covariance": covariance,
        "rmse": float(np.sqrt(np.mean(residuals**2)))
    }
  
