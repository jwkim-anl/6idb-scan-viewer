"""The baseline window's search box: typing narrows the table to the fields named."""

import tempfile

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

FIELDS = {"huber_euler_y": 1.5, "huber_euler_z": 2.5, "psic_eta": 3.0, "sample_temp": 300.0}


def shown(w):
    table = w.baseline_table
    return [table.item(r, 0).text() for r in range(table.rowCount())
            if not table.isRowHidden(r)]


def test_search_keeps_the_fields_with_every_word_through_a_resort_and_a_new_file():
    with Sandbox() as d:
        write_master(d / "s_00001_master.hdf", baseline=FIELDS)
        write_master(d / "s_00002_master.hdf", baseline=FIELDS)
        w = sv.HdfViewer(d)
        w.select_scans([1, 2])
        w._show_baseline_window()
        APP.processEvents()
        assert len(shown(w)) == 5                       # energy and the four
        assert w.baseline_count.text() == "5 fields"

        w.baseline_search.setText("EULER  y")           # any case, any spacing
        assert shown(w) == ["huber_euler_y"]
        assert w.baseline_count.text() == "1 of 5 fields"

        w.baseline_search.setText("euler")
        w.baseline_table.sortItems(0, QtCore.Qt.DescendingOrder)
        assert shown(w) == ["huber_euler_z", "huber_euler_y"]

        w.baseline_combo.setCurrentText("s_00002_master.hdf")
        APP.processEvents()
        assert sorted(shown(w)) == ["huber_euler_y", "huber_euler_z"]

        w.baseline_search.setText("nothing")
        assert shown(w) == [] and w.baseline_count.text() == "0 of 5 fields"
        w.baseline_search.clear()
        assert len(shown(w)) == 5
        w._baseline_window.close()
        w.close()
