import numpy as np
import matplotlib.pyplot as plt
from scipy.special import spherical_jn, spherical_yn, sph_harm_y

# Parameters
k = 8.0
Lmax = 5
N = 500
extent = 1.25
rmin = 0.01  # small mask radius around the singular center

# Cartesian grid on the plane y = 0
x = np.linspace(-extent, extent, N)
z = np.linspace(-extent, extent, N)
X, Z = np.meshgrid(x, z)
Y = np.zeros_like(X)

R = np.sqrt(X**2 + Y**2 + Z**2)
THETA = np.arccos(np.divide(Z, R, out=np.zeros_like(R), where=R > 0))
PHI = np.arctan2(Y, X)

THETA[R == 0] = 0.0
PHI[R == 0] = 0.0

# Build incoming Hankel modes h_l^(2) = j_l - i y_l
modes = []
for l in range(Lmax + 1):
    for m in range(-l, l + 1):
        jl = spherical_jn(l, k * R)
        yl = spherical_yn(l, k * R)
        hl2 = jl - 1j * yl
        Ylm = sph_harm_y(l, m, THETA, PHI)
        U = np.real(hl2 * Ylm)
        U = np.ma.masked_where(R < rmin, U)  # mask the singular core
        modes.append((l, m, U))

n_modes = len(modes)
ncols = 4
nrows = int(np.ceil(n_modes / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), constrained_layout=True)

for ax in axes.flat[n_modes:]:
    ax.axis("off")

for ax, (l, m, U) in zip(axes.flat, modes):
    finite_vals = U.compressed()
    vmax = np.max(np.abs(finite_vals)) + 1e-14 if finite_vals.size else 1.0
    ax.imshow(
        U,
        extent=[-extent, extent, -extent, extent],
        origin="lower",
        cmap="plasma",
        vmin=-vmax,
        vmax=vmax,
        interpolation="bilinear",
    )
    # draw masked singular core
    circ = plt.Circle((0, 0), rmin, fill=False, linewidth=0.6)
    ax.add_patch(circ)

    ax.set_title(rf"$\ell={l},\,m={m}$", fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_aspect("equal")

fig.suptitle(
    r"Incoming Helmholtz modes on the plane $y=0$: $\Re\{h_\ell^{(2)}(kr)Y_{\ell m}(\theta,\phi)\}$",
    fontsize=14
)
plt.show()

