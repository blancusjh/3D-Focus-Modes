import numpy as np
from scipy.special import spherical_jn
from scipy.special import sph_harm_y as sph_harm
from plot_in_pyramid import plot_in_pyramid



# Parameters
k = 8.0          # wavenumber
Lmax = 5         # maximum l
N = 500          # grid size
extent = 1.25    # spatial extent

coords = np.linspace(-extent, extent, N)

planes = [
    ("y", "x", "z", "y0"),
    ("x", "y", "z", "x0"),
    ("z", "x", "y", "z0"),
]

for fixed_axis, a1, a2, suffix in planes:
    A1, A2 = np.meshgrid(coords, coords)
    zeros = np.zeros_like(A1)

    if fixed_axis == "x":
        X, Y, Z = zeros, A1, A2
    elif fixed_axis == "y":
        X, Y, Z = A1, zeros, A2
    else:
        X, Y, Z = A1, A2, zeros

    R = np.sqrt(X**2 + Y**2 + Z**2)
    THETA = np.arccos(np.divide(Z, R, out=np.zeros_like(R), where=R > 0))
    PHI = np.arctan2(Y, X)

    # Avoid undefined angular values exactly at r=0
    THETA[R == 0] = 0.0
    PHI[R == 0] = 0.0

    # Build plots for all modes up to l=5
    modes = []
    for l in range(Lmax + 1):
        for m in range(-l, l + 1):
            jl = spherical_jn(l, k * R)
            # sph_harm_y signature: (n, m, theta, phi) -> (l, m, polar, azimuth)
            Ylm = sph_harm(l, m, THETA, PHI)
            U = np.real(jl * Ylm)
            modes.append((l, m, U))

    plot_in_pyramid(
        modes=modes,
        Lmax=Lmax,
        extent=extent,
        suptitle=(
            rf"Modos interiores regulares de la ecuación de Helmholtz en el plano${fixed_axis}=0$: "
            r"$\Re\{j_\ell(kr)Y_{\ell m}(\theta,\phi)\}$"
        ),
        xlabel=a1,
        ylabel=a2,
        save_path=f"regular_modes_{suffix}.png",
        show=False,
    )
