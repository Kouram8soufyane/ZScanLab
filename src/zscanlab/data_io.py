
import numpy as np
import pandas as pd


def load_zscan_csv(
    filepath,
    z_column="z",
    transmission_column="transmission",
    delimiter=","
):
    """
    Load experimental Z-scan data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    z_column : str
        Column containing sample positions.
    transmission_column : str
        Column containing normalized transmission.
    delimiter : str
        CSV separator.

    Returns
    -------
    z : numpy.ndarray
        Sample positions in metres.
    transmission : numpy.ndarray
        Normalized transmission.
    """

    data = pd.read_csv(filepath, sep=delimiter)

    required_columns = [z_column, transmission_column]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    z = pd.to_numeric(
        data[z_column], errors="coerce"
    ).to_numpy(dtype=float)

    transmission = pd.to_numeric(
        data[transmission_column], errors="coerce"
    ).to_numpy(dtype=float)

    if len(z) < 4:
        raise ValueError(
            "At least four measurements are required."
        )

    if not np.all(np.isfinite(z)):
        raise ValueError(
            "Position data contain missing or invalid values."
        )

    if not np.all(np.isfinite(transmission)):
        raise ValueError(
            "Transmission data contain missing or invalid values."
        )

    if np.ptp(z) <= 0:
        raise ValueError(
            "Sample positions must not all be identical."
        )

    return z, transmission
  
