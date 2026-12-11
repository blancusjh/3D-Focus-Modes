import argparse
import sys

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PyQt5 import QtCore, QtWidgets
from scipy.special import spherical_jn
from scipy.special import sph_harm_y as sph_harm

K = 8.0
N = 120
EXTENT = 1.25
LMAX_UI = 12
CMAP = "hot"
BG = "#0a0a0a"
OPACITY = np.array([0.0, 0.0, 0.01, 0.03, 0.07, 0.14, 0.22, 0.32])
CMAPS = ["hot", "hot_r", "inferno", "magma", "plasma", "viridis", "cividis", "turbo", "gray"]
OPACITY_PRESETS = {
    "very_transparent": np.array([0.0, 0.0, 0.004, 0.01, 0.03, 0.06, 0.10, 0.16]),
    "transparent": np.array([0.0, 0.0, 0.01, 0.03, 0.07, 0.14, 0.22, 0.32]),
    "balanced": np.array([0.0, 0.0, 0.02, 0.06, 0.12, 0.22, 0.36, 0.52]),
    "dense": np.array([0.0, 0.01, 0.04, 0.10, 0.22, 0.40, 0.62, 0.85]),
}


def spherical_coords(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.divide(z, r, out=np.zeros_like(r), where=r > 0))
    phi = np.arctan2(y, x)
    theta[r == 0] = 0.0
    phi[r == 0] = 0.0
    return r, theta, phi


def make_scalar(u, scalar_mode):
    if scalar_mode == "magnitude":
        scalar = np.abs(u)
        lo, hi = np.percentile(scalar, [72.0, 99.6])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = 0.0, float(np.max(scalar) + 1e-14)
        return scalar, [float(lo), float(hi)], r"|Re(j_l(kr)Y_lm)|"

    scalar = np.real(u)
    hi = np.percentile(np.abs(scalar), 99.4)
    if not np.isfinite(hi) or hi <= 0:
        hi = float(np.max(np.abs(scalar)) + 1e-14)
    return scalar, [-float(hi), float(hi)], r"Re(j_l(kr)Y_lm)"


def normal_from_angles(theta_deg, phi_deg):
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    return np.array([
        np.sin(th) * np.cos(ph),
        np.sin(th) * np.sin(ph),
        np.cos(th),
    ])


def viewup_for_normal(normal):
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.array([0.0, 1.0, 0.0])
    return y_axis if abs(np.dot(normal, z_axis)) > 0.95 else z_axis


class FieldWindow(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.l = int(args.l)
        self.m = int(args.m)
        self.extent = float(args.extent)
        self.n = int(args.n)
        self.ka = float(args.ka)
        self.theta_deg = float(args.theta)
        self.phi_deg = float(args.phi)
        self.scalar_mode = args.scalar_mode
        self.cmap = CMAP
        self.opacity_preset = "transparent"
        self.show_reference_plane = True
        self.volume_actor = None
        self.slice_actor = None
        self.ref_plane_actor = None
        self.title_expr = ""

        self._build_domain()
        self._build_ui()
        self.refresh(update_field=True)

    def _build_domain(self):
        coords = np.linspace(-self.extent, self.extent, self.n)
        self.x, self.y, self.z = np.meshgrid(coords, coords, coords, indexing="ij")
        self.r, theta_grid, phi_grid = spherical_coords(self.x, self.y, self.z)
        self.theta_grid = theta_grid
        self.phi_grid = phi_grid
        self._update_ylm()

        dx = float(coords[1] - coords[0])
        self.grid = pv.ImageData(
            dimensions=(self.n, self.n, self.n),
            spacing=(dx, dx, dx),
            origin=(-self.extent, -self.extent, -self.extent),
        )

    def _build_ui(self):
        self.setWindowTitle("Helmholtz Field Viewer (PyQt5)")
        self.resize(2200, 1200)

        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        controls = self._build_controls()
        layout.addWidget(controls, stretch=0)

        views = QtWidgets.QWidget(self)
        views_layout = QtWidgets.QHBoxLayout(views)

        self.volume_view = QtInteractor(views)
        self.slice_view = QtInteractor(views)
        self.volume_view.set_background(BG)
        self.slice_view.set_background(BG)

        views_layout.addWidget(self.volume_view, stretch=1)
        views_layout.addWidget(self.slice_view, stretch=1)
        layout.addWidget(views, stretch=1)

    def _build_controls(self):
        panel = QtWidgets.QGroupBox("Controls", self)
        form = QtWidgets.QFormLayout(panel)

        self.l_spin = QtWidgets.QSpinBox(panel)
        self.l_spin.setRange(0, LMAX_UI)
        self.l_spin.setValue(self.l)
        self.m_spin = QtWidgets.QSpinBox(panel)
        self.m_spin.setRange(-self.l, self.l)
        self.m_spin.setValue(self.m)

        self.theta_slider, self.theta_spin, theta_row = self._slider_spin_row(
            vmin=0.0, vmax=180.0, value=self.theta_deg, step=0.1, scale=10
        )
        self.phi_slider, self.phi_spin, phi_row = self._slider_spin_row(
            vmin=0.0, vmax=360.0, value=self.phi_deg, step=0.1, scale=10
        )
        self.ka_slider, self.ka_spin, ka_row = self._slider_spin_row(
            vmin=0.2, vmax=30.0, value=self.ka, step=0.01, scale=100
        )

        self.mode_combo = QtWidgets.QComboBox(panel)
        self.mode_combo.addItems(["real", "magnitude"])
        self.mode_combo.setCurrentText(self.scalar_mode)

        self.cmap_combo = QtWidgets.QComboBox(panel)
        self.cmap_combo.addItems(CMAPS)
        self.cmap_combo.setCurrentText(self.cmap)

        self.opacity_combo = QtWidgets.QComboBox(panel)
        self.opacity_combo.addItems(list(OPACITY_PRESETS.keys()))
        self.opacity_combo.setCurrentText(self.opacity_preset)

        self.plane_check = QtWidgets.QCheckBox("show in 3D")
        self.plane_check.setChecked(self.show_reference_plane)

        self.l_spin.valueChanged.connect(self.on_l_changed)
        self.m_spin.valueChanged.connect(self.on_m_changed)
        self.theta_slider.valueChanged.connect(self.on_theta_slider_changed)
        self.theta_spin.valueChanged.connect(self.on_theta_spin_changed)
        self.phi_slider.valueChanged.connect(self.on_phi_slider_changed)
        self.phi_spin.valueChanged.connect(self.on_phi_spin_changed)
        self.ka_slider.valueChanged.connect(self.on_ka_slider_changed)
        self.ka_spin.valueChanged.connect(self.on_ka_spin_changed)
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        self.cmap_combo.currentTextChanged.connect(self.on_cmap_changed)
        self.opacity_combo.currentTextChanged.connect(self.on_opacity_changed)
        self.plane_check.toggled.connect(self.on_plane_toggled)

        form.addRow("l", self.l_spin)
        form.addRow("m", self.m_spin)
        form.addRow("theta", theta_row)
        form.addRow("phi", phi_row)
        form.addRow("ka", ka_row)
        form.addRow("scalar", self.mode_combo)
        form.addRow("colormap", self.cmap_combo)
        form.addRow("opacity", self.opacity_combo)
        form.addRow("ref plane", self.plane_check)

        info = QtWidgets.QLabel(f"n={self.n}, extent={self.extent}")
        info.setWordWrap(True)
        form.addRow("params", info)

        return panel

    def _slider_spin_row(self, vmin, vmax, value, step, scale):
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(int(round(vmin * scale)), int(round(vmax * scale)))
        slider.setValue(int(round(value * scale)))
        spin = QtWidgets.QDoubleSpinBox(self)
        spin.setRange(vmin, vmax)
        spin.setSingleStep(step)
        spin.setDecimals(2 if scale == 100 else 1)
        spin.setValue(value)
        spin.setMinimumWidth(90)
        return slider, spin, self._labeled(slider, spin)

    def _labeled(self, slider, label):
        row = QtWidgets.QWidget(self)
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(slider, stretch=1)
        h.addWidget(label, stretch=0)
        return row

    def on_theta_changed(self, value):
        self.theta_deg = float(value)
        self.refresh(update_field=False)

    def on_theta_slider_changed(self, value):
        v = float(value) / 10.0
        self.theta_spin.blockSignals(True)
        self.theta_spin.setValue(v)
        self.theta_spin.blockSignals(False)
        self.on_theta_changed(v)

    def on_theta_spin_changed(self, value):
        self.theta_slider.blockSignals(True)
        self.theta_slider.setValue(int(round(float(value) * 10.0)))
        self.theta_slider.blockSignals(False)
        self.on_theta_changed(float(value))

    def on_l_changed(self, value):
        self.l = int(value)
        self.m_spin.blockSignals(True)
        self.m_spin.setRange(-self.l, self.l)
        if self.m < -self.l:
            self.m = -self.l
            self.m_spin.setValue(self.m)
        elif self.m > self.l:
            self.m = self.l
            self.m_spin.setValue(self.m)
        self.m_spin.blockSignals(False)
        self._update_ylm()
        self.refresh(update_field=True)

    def on_m_changed(self, value):
        self.m = int(value)
        self._update_ylm()
        self.refresh(update_field=True)

    def on_phi_changed(self, value):
        self.phi_deg = float(value)
        self.refresh(update_field=False)

    def on_phi_slider_changed(self, value):
        v = float(value) / 10.0
        self.phi_spin.blockSignals(True)
        self.phi_spin.setValue(v)
        self.phi_spin.blockSignals(False)
        self.on_phi_changed(v)

    def on_phi_spin_changed(self, value):
        self.phi_slider.blockSignals(True)
        self.phi_slider.setValue(int(round(float(value) * 10.0)))
        self.phi_slider.blockSignals(False)
        self.on_phi_changed(float(value))

    def on_ka_changed(self, value):
        self.ka = float(value)
        self.refresh(update_field=True)

    def on_ka_slider_changed(self, value):
        v = float(value) / 100.0
        self.ka_spin.blockSignals(True)
        self.ka_spin.setValue(v)
        self.ka_spin.blockSignals(False)
        self.on_ka_changed(v)

    def on_ka_spin_changed(self, value):
        self.ka_slider.blockSignals(True)
        self.ka_slider.setValue(int(round(float(value) * 100.0)))
        self.ka_slider.blockSignals(False)
        self.on_ka_changed(float(value))

    def on_mode_changed(self, mode):
        self.scalar_mode = mode
        self.refresh(update_field=True)

    def on_cmap_changed(self, cmap):
        self.cmap = cmap
        self.refresh(update_field=False)

    def on_opacity_changed(self, preset):
        self.opacity_preset = preset
        self.refresh(update_field=False)

    def on_plane_toggled(self, checked):
        self.show_reference_plane = bool(checked)
        self.refresh(update_field=False)

    def _update_ylm(self):
        self.ylm = sph_harm(self.l, self.m, self.theta_grid, self.phi_grid)

    def build_plane(self):
        normal = normal_from_angles(self.theta_deg, self.phi_deg)
        plane = pv.Plane(
            center=(0.0, 0.0, 0.0),
            direction=normal,
            i_size=2.0 * self.extent,
            j_size=2.0 * self.extent,
            i_resolution=self.n - 1,
            j_resolution=self.n - 1,
        )
        return normal, plane

    def update_field(self):
        k = self.ka / self.extent
        u = np.real(spherical_jn(self.l, k * self.r) * self.ylm)
        scalar, clim, title_expr = make_scalar(u, self.scalar_mode)
        self.grid["U"] = scalar.ravel(order="F")
        self.clim = clim
        self.title_expr = title_expr

    def update_volume(self):
        normal, plane = self.build_plane()
        if self.volume_actor is not None:
            self.volume_view.remove_actor(self.volume_actor)
        self.volume_actor = self.volume_view.add_volume(
            self.grid,
            scalars="U",
            cmap=self.cmap,
            clim=self.clim,
            opacity=OPACITY_PRESETS[self.opacity_preset],
            shade=True,
            show_scalar_bar=False,
        )
        if self.ref_plane_actor is not None:
            self.volume_view.remove_actor(self.ref_plane_actor)
            self.ref_plane_actor = None
        if self.show_reference_plane:
            self.ref_plane_actor = self.volume_view.add_mesh(
                plane,
                color="cyan",
                opacity=0.22,
                style="wireframe",
                line_width=1.2,
            )
        self.volume_view.add_axes(line_width=2)
        self.volume_view.show_grid(xtitle="x", ytitle="y", ztitle="z", color="white")
        self.volume_view.view_isometric()

    def update_slice(self):
        normal, plane = self.build_plane()
        sampled = plane.sample(self.grid)

        if self.slice_actor is not None:
            self.slice_view.remove_actor(self.slice_actor)
        self.slice_actor = self.slice_view.add_mesh(
            sampled,
            scalars="U",
            cmap=self.cmap,
            clim=self.clim,
            lighting=False,
            show_edges=False,
            show_scalar_bar=False,
        )

        self.slice_view.add_axes(line_width=2)
        self.slice_view.show_grid(xtitle="u", ytitle="v", ztitle="n", color="white")
        self.slice_view.camera_position = [
            tuple(-3.0 * self.extent * normal),
            (0.0, 0.0, 0.0),
            tuple(viewup_for_normal(normal)),
        ]
        self.slice_view.camera.parallel_projection = True

    def update_text(self):
        txt = (
            rf"{self.title_expr}, l={self.l}, m={self.m}, "
            rf"ka={self.ka:.3f}, \theta={self.theta_deg:.1f}^\circ, \phi={self.phi_deg:.1f}^\circ"
        )
        self.volume_view.add_text(txt, position="upper_left", font_size=11, color="white", name="main_text")
        self.slice_view.add_text("2D center plane", position="upper_left", font_size=11, color="white", name="slice_text")

    def refresh(self, update_field=True):
        if update_field:
            self.update_field()
        self.update_volume()
        self.update_slice()
        self.update_text()
        self.volume_view.render()
        self.slice_view.render()



def parse_args():
    p = argparse.ArgumentParser(description="PyQt5 app: 3D volume + 2D oriented slice with sliders")
    p.add_argument("--l", type=int, default=2)
    p.add_argument("--m", type=int, default=1)
    p.add_argument("--n", type=int, default=N)
    p.add_argument("--extent", type=float, default=EXTENT)
    p.add_argument("--scalar-mode", choices=("real", "magnitude"), default="real")
    p.add_argument("--ka", type=float, default=K * EXTENT)
    p.add_argument("--theta", type=float, default=45.0)
    p.add_argument("--phi", type=float, default=45.0)
    return p.parse_args()


def validate_args(args):
    if args.l < 0:
        raise ValueError("l must be >= 0")
    if abs(args.m) > args.l:
        raise ValueError("m must satisfy -l <= m <= l")
    if args.n < 8:
        raise ValueError("n must be >= 8")


def main():
    args = parse_args()
    validate_args(args)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = FieldWindow(args)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
