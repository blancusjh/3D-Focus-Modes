import numpy as np
import pyvista as pv
from scipy.special import spherical_jn
from scipy.special import sph_harm_y as sph_harm

pv.OFF_SCREEN = True

# Parameters
k = 8.0           # wavenumber
Lmax = 5          # maximum l
N = 120           # grid size per plane (reduced for 3D rendering cost)
extent = 1.25     # spatial extent
warp_fraction = 0.25  # max warp relative to extent

coords = np.linspace(-extent, extent, N)

planes = [
    ("y", "x", "z", "y0", np.array([0.0, 1.0, 0.0])),
    ("x", "y", "z", "x0", np.array([1.0, 0.0, 0.0])),
    ("z", "x", "y", "z0", np.array([0.0, 0.0, 1.0])),
]


def plane_coordinates(fixed_axis, coords_1d):
    a1, a2 = np.meshgrid(coords_1d, coords_1d)
    zeros = np.zeros_like(a1)

    if fixed_axis == "x":
        x, y, z = zeros, a1, a2
    elif fixed_axis == "y":
        x, y, z = a1, zeros, a2
    else:
        x, y, z = a1, a2, zeros

    return x, y, z


nrows = Lmax + 1
ncols = 2 * Lmax + 1

for fixed_axis, a1_label, a2_label, suffix, normal in planes:
    X, Y, Z = plane_coordinates(fixed_axis, coords)

    R = np.sqrt(X**2 + Y**2 + Z**2)
    THETA = np.arccos(np.divide(Z, R, out=np.zeros_like(R), where=R > 0))
    PHI = np.arctan2(Y, X)

    THETA[R == 0] = 0.0
    PHI[R == 0] = 0.0

    plotter = pv.Plotter(
        shape=(nrows, ncols),
        off_screen=True,
        window_size=(300 * ncols, 300 * nrows),
        border=False,
    )
    plotter.set_background("white")

    for l in range(Lmax + 1):
        start_col = Lmax - l
        for m in range(-l, l + 1):
            col = start_col + (m + l)
            row = l

            jl = spherical_jn(l, k * R)
            Ylm = sph_harm(l, m, THETA, PHI)
            U = np.real(jl * Ylm)

            vmax = np.max(np.abs(U)) + 1e-14
            warp_scale = (warp_fraction * extent) / vmax

            Xw = X + normal[0] * U * warp_scale
            Yw = Y + normal[1] * U * warp_scale
            Zw = Z + normal[2] * U * warp_scale

            grid = pv.StructuredGrid(Xw, Yw, Zw)
            grid["U"] = U.ravel(order="F")

            plotter.subplot(row, col)
            plotter.add_mesh(
                grid,
                scalars="U",
                cmap="RdBu_r",
                clim=[-vmax, vmax],
                show_edges=False,
                show_scalar_bar=False,
            )
            plotter.add_text(
                rf"l={l}, m={m}",
                position="upper_left",
                font_size=10,
                color="black",
            )
            plotter.view_isometric()

    plotter.screenshot(f"regular_modes_3d_{suffix}.png")
    plotter.close()

    print(f"Saved regular_modes_3d_{suffix}.png ({fixed_axis}=0; axes: {a1_label}, {a2_label})")
