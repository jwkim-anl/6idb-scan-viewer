"""Log X: the curves' X axis, and its twins, on a log scale."""

import tempfile

import numpy as np
import pytest
from helpers import Sandbox, write_master

pytest.importorskip("pyqtgraph")    # the scan browser imports the image window
from PyQt5 import QtCore, QtWidgets

QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat, QtCore.QSettings.UserScope,
                         tempfile.mkdtemp())
QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                         tempfile.mkdtemp())

import scan_viewer as sv

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_log_x_scales_every_axis_masks_nonpositive_and_drops_only_the_x_zoom():
    with Sandbox() as d:
        # X from -1 to 9: the two points at or below zero cannot be drawn.
        write_master(d / "s_00001_master.hdf", points=11,
                     extra_primary={"psic_eta": np.linspace(-1.0, 9.0, 11)})
        w = sv.HdfViewer(d)
        w.select_scans([1])
        w._set_y_fields(["lambda250k_stats1_total", "Ion_Chamber_1"])
        w.separate_y_btn.setChecked(True)
        w.derivative_btn.setChecked(True)
        APP.processEvents()
        w.curve_ax.set_xlim(2.0, 3.0)
        w.curve_ax.set_ylim(1.0, 500.0)

        w.log_x_btn.setChecked(True)
        APP.processEvents()
        axes = [w.curve_ax, w.deriv_ax, *w._extra_axes]
        assert [axis.get_xscale() for axis in axes] == ["log"] * len(axes)
        assert w.curve_ax.get_yscale() == "linear"
        assert tuple(w.curve_ax.get_ylim()) == (1.0, 500.0)    # Y zoom kept
        low, high = w.curve_ax.get_xlim()
        assert low > 0 and high >= 9.0                         # X autoscaled
        assert w.state()["log_x"] is True

        w.log_x_btn.setChecked(False)
        APP.processEvents()
        assert w.curve_ax.get_xscale() == "linear"
        w.set_state({"log_x": True})
        assert w.log_x_btn.isChecked()
        w.close()
