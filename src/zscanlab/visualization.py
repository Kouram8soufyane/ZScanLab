
import numpy as np
import matplotlib.pyplot as plt


def plot_zscan(z, experimental, fitted=None,
               title="Open Aperture Z-scan",
               xlabel="Sample position z",
               ylabel="Normalized transmission"):

    """
    Plot experimental Z-scan data and fitted theoretical curve.
    """

    z = np.asarray(z, dtype=float)
    experimental = np.asarray(experimental, dtype=float)

    if z.shape != experimental.shape:
        raise ValueError("Input arrays must have the same shape.")

    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(experimental)):
        raise ValueError("Data must contain finite values.")

    order = np.argsort(z)

    plt.figure(figsize=(8, 5))

    plt.scatter(
        z,
        experimental,
        label="Experimental data",
        marker="o"
    )

    if fitted is not None:
        fitted = np.asarray(fitted, dtype=float)

        if fitted.shape != z.shape:
            raise ValueError("Fitted data must have the same shape.")

        plt.plot(
            z[order],
            fitted[order],
            label="Theoretical fit",
            linewidth=2
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
                 
