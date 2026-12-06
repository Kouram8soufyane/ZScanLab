
from zscanlab.closed_aperture import closed_aperture
from zscanlab.fitting import fit_closed_aperture


def test_closed_aperture_positive_phase():
    """Test positive nonlinear phase shift."""

    z = np.linspace(-5, 5, 301)

    true_z0 = 0.2
    true_zR = 1.0
    true_delta_phi = 0.15

    transmission = closed_aperture(
        z, true_z0, true_zR, true_delta_phi
    )

    results, covariance = fit_closed_aperture(
        z, transmission
    )

    assert np.isclose(results["z0"], true_z0, atol=1e-4)
    assert np.isclose(results["zR"], true_zR, atol=1e-4)
    assert np.isclose(
        results["delta_phi"], true_delta_phi, atol=1e-4
    )


def test_closed_aperture_negative_phase():
    """Test negative nonlinear phase shift."""

    z = np.linspace(-5, 5, 301)

    true_z0 = -0.2
    true_zR = 1.0
    true_delta_phi = -0.15

    transmission = closed_aperture(
        z, true_z0, true_zR, true_delta_phi
    )

    results, covariance = fit_closed_aperture(
        z, transmission
    )

    assert np.isclose(results["z0"], true_z0, atol=1e-4)
    assert np.isclose(results["zR"], true_zR, atol=1e-4)
    assert np.isclose(
        results["delta_phi"], true_delta_phi, atol=1e-4
    )
    
