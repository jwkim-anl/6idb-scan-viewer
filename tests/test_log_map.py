"""Log colour: a map's scale on a log one, from the cells above zero."""

import tempfile
import warnings

import numpy as np
import pytest
from helpers import Sandbox, write_master

pytest.importorskip("pyqtgraph")    # the scan browser imports the image window
from matplotlib.colors import LogNorm
from PyQt5 import QtCore, QtWidgets

QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat, QtCore.QSettings.UserScope,
                         tempfile.mkdtemp())
QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                         tempfile.mkdtemp())

import scan_viewer as sv

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_log_limits_come_from_the_cells_above_zero():
    z = np.array([[0.0, -3.0, np.nan], [1.0, 10.0, 1000.0]])
    assert sv.log_limits(z) == (1.0, 1000.0, "neither", 2)    # NaN is not counted
    # clipped over the drawn cells: 0.5% of 200 positive cells is one each end
    many = np.concatenate([np.zeros(50), np.logspace(0, 4, 200)])
    low, high, extend, blank = sv.log_limits(many, 0.5)
    assert 1.0 < low < high < 1.0e4 and extend == "both" and blank == 50
    assert sv.log_limits(np.array([0.0, -1.0, np.nan])) is None
    assert sv.log_limits(np.array([5.0, 5.0, 0.0])) == (0.5, 5.0, "neither", 1)


def raster(d):
    slow = np.repeat(np.arange(3.0), 4)
    fast = np.tile(np.arange(4.0), 3)
    value = 10.0 ** (slow + fast / 4.0)
    value[0], value[5] = 0.0, -2.0
    return write_master(d / "s_00006_master.hdf", points=12, plan="grid_scan",
                        motors=("m_slow", "m_fast"),
                        extra_primary={"m_slow": slow, "m_fast": fast, "det": value})


def test_log_colour_on_a_raster_blanks_what_it_cannot_place():
    with Sandbox() as d:
        raster(d)
        w = sv.HdfViewer(d)
        w.select_scans([6])
        w._set_y_fields(["det"])
        APP.processEvents()
        mesh = w.ax.collections[0]
        assert not isinstance(mesh.norm, LogNorm)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            w.log_map_btn.setChecked(True)
            APP.processEvents()
        mesh = w.ax.collections[0]
        assert isinstance(mesh.norm, LogNorm)
        assert (mesh.norm.vmin, mesh.norm.vmax) == (10.0 ** 0.25, 10.0 ** 2.75)
        assert "[2 at or below zero, left blank]" in w.ax.get_title()
        assert w.state()["log_map"] is True

        w.clip_btn.setChecked(True)                 # the clip, over drawn cells
        APP.processEvents()
        mesh = w.ax.collections[0]
        assert isinstance(mesh.norm, LogNorm) and mesh.norm.vmin > 1.0
        assert "[log scale " in w.ax.get_title()

        w.log_map_btn.setChecked(False)
        APP.processEvents()
        assert not isinstance(w.ax.collections[0].norm, LogNorm)
        w.close()


def draw(w, grid):
    """What _update_plot does around _plot_grid: start from empty axes."""
    if w._colorbar is not None:
        w._colorbar.remove()
        w._colorbar = None
    w.ax.clear()
    w._plot_grid(w._selected_paths(), grid, "det", None, None, None)
    w.canvas.draw()


def test_log_colour_on_measured_points_and_on_nothing_positive():
    with Sandbox() as d:
        raster(d)
        w = sv.HdfViewer(d)
        w.select_scans([6])
        w.log_map_btn.setChecked(True)
        rng = np.random.default_rng(0)
        x, y = rng.uniform(0, 1, 40), rng.uniform(0, 1, 40)
        z = 10.0 ** (3 * x)
        z[:3] = [0.0, -1.0, np.nan]
        grid = {"x": x, "y": y, "z": z, "x_name": "cryo_x", "y_name": "cryo_y",
                "scattered": True, "points": 40}
        draw(w, grid)
        assert isinstance(w.ax.collections[0].norm, LogNorm)
        assert "[2 at or below zero, left blank]" in w.ax.get_title()

        grid["z"] = np.array([0.0, -1.0] * 20)
        draw(w, grid)
        assert not isinstance(w.ax.collections[0].norm, LogNorm)
        assert "[nothing above zero for a log scale]" in w.ax.get_title()
        w.close()
