import numpy as np
from scipy.special import spherical_jn
from scipy.special import spherical_yn
from scipy.special import sph_harm_y as sph_harm
from plot_in_pyramid import plot_in_pyramid



# Parameters
k = 8.0          # wavenumber
Lmax = 5         # maximum l
N = 500          # grid size
extent = 1.25    # spatial extent

# Cartesian grid on the plane y=0
x = np.linspace(-extent, extent, N)
z = np.linspace(-extent, extent, N)
X, Z = np.meshgrid(x, z)
Y = np.zeros_like(X)

R = np.sqrt(X**2 + Y**2 + Z**2)
THETA = np.arccos(np.divide(Z, R, out=np.zeros_like(R), where=R > 0))
PHI = np.arctan2(Y, X)

# Avoid undefined angular values exactly at r=0
THETA[R == 0] = 0.0
PHI[R == 0] = 0.0

# Build plots for all modes up to l=5 using h_l^(2) = j_l - i y_l
modes = []
kr = k * R
r_min = 2 * extent / (N - 1)
r_mask = R < r_min

for l in range(Lmax + 1):
    for m in range(-l, l + 1):

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            hl2 = spherical_jn(l, kr) - 1j * spherical_yn(l, kr)

        hl2[r_mask] = 0.0
        hl2[~np.isfinite(hl2)] = 0.0
        # sph_harm_y signature: (n, m, theta, phi) -> (l, m, polar, azimuth)
        Ylm = sph_harm(l, m, THETA, PHI)
        U = np.real(hl2 * Ylm)
        modes.append((l, m, U))

plot_in_pyramid(
    modes=modes,
    Lmax=Lmax,
    extent=extent,
    suptitle=r"Helmholtz modes on the plane $y=0$: $\Re\{h_\ell^{(2)}(kr)Y_{\ell m}(\theta,\phi)\}$",
)
