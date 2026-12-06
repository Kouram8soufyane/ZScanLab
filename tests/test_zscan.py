
import numpy as np

from zscanlab.open_aperture import open_aperture
from zscanlab.fitting import fit_open_aperture


def test_positive_q0():
    """Test nonlinear absorption (positive q0)."""

    z = np.linspace(-5, 5, 201)

    true_z0 = 0.25
    true_zR = 0.9
    true_q0 = 0.3

    transmission = open_aperture(
        z, true_z0, true_zR, true_q0
    )

    results, covariance = fit_open_aperture(
        z, transmission
    )

    assert np.isclose(results["z0"], true_z0, atol=1e-4)
    assert np.isclose(results["zR"], true_zR, atol=1e-4)
    assert np.isclose(results["q0"], true_q0, atol=1e-4)


def test_negative_q0():
    """Test saturable absorption (negative q0)."""

    z = np.linspace(-5, 5, 201)

    true_z0 = -0.2
    true_zR = 1.1
    true_q0 = -0.3

    transmission = open_aperture(
        z, true_z0, true_zR, true_q0
    )

    results, covariance = fit_open_aperture(
        z, transmission
    )

    assert np.isclose(results["z0"], true_z0, atol=1e-4)
    assert np.isclose(results["zR"], true_zR, atol=1e-4)
    assert np.isclose(results["q0"], true_q0, atol=1e-4)


if __name__ == "__main__":
    test_positive_q0()
    test_negative_q0()
    print("All Z-scan fitting tests passed!")
    
