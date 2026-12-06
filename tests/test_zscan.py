
import numpy as np

from zscanlab.open_aperture import open_aperture
from zscanlab.fitting import fit_open_aperture


def test_open_aperture_fit():

    z = np.linspace(-10, 10, 101)

    true_z0 = 0.0
    true_zR = 2.0
    true_q0 = 0.3

    transmission = open_aperture(
        z, true_z0, true_zR, true_q0
    )

    results, covariance = fit_open_aperture(
        z, transmission
    )

    assert np.isclose(results["z0"], true_z0, atol=1e-4)
    assert np.isclose(results["zR"], true_zR, atol=1e-3)
    assert np.isclose(results["q0"], true_q0, atol=1e-4)


if __name__ == "__main__":
    test_open_aperture_fit()
    print("All Z-scan tests passed!")
  
