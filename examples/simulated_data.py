
import numpy as np
import sys
from pathlib import Path

# Add the src directory to Python's import path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from zscanlab.open_aperture import open_aperture
from zscanlab.fitting import fit_open_aperture
from zscanlab.visualization import plot_zscan


def main():

    # Experimental simulation parameters
    z0 = 0.0
    zR = 2.0
    q0 = 0.3

    # Sample positions
    z = np.linspace(-10, 10, 101)

    # Generate theoretical transmission
    theoretical = open_aperture(z, z0, zR, q0)

    # Add simulated measurement noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.003, len(z))
    experimental = theoretical + noise

    # Fit the simulated measurements
    parameters, covariance = fit_open_aperture(
        z, experimental
    )

    fitted = open_aperture(
        z,
        parameters["z0"],
        parameters["zR"],
        parameters["q0"]
    )

    # Display fitted parameters
    print("Fitted parameters:")
    for name, value in parameters.items():
        print(f"{name}: {value:.5f}")

    # Plot experimental and fitted curves
    plot_zscan(
        z,
        experimental,
        fitted,
        title="ZScanLab - Open Aperture Simulation"
    )


if __name__ == "__main__":
    main()
