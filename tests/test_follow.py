"""The scan browser following the database: the live row beside the files.

No helper process: the window is handed the messages the helper prints, over
master files made here, so what is pinned, selected and redrawn can be
checked without a database.
"""

import os
import tempfile

import pytest
from helpers import Sandbox, write_master

pytest.importorskip("pyqtgraph")    # the scan browser imports the image window
from PyQt5 import QtCore, QtWidgets

# Before the window exists, so nothing it remembers lands in the real settings.
QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat, QtCore.QSettings.UserScope,
                         tempfile.mkdtemp())
QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                         tempfile.mkdtemp())

import scan_viewer as sv

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Window:
    """A browser on *directory*, pretending a helper is running."""

    def __init__(self, directory, db):
        self.w = sv.HdfViewer(directory)
        self.db = db
        self.w._broker = object()           # stands in for the process
        self.w._broker_dir = db
        self.w._select_live_pending = True

    def wrote(self, name, uid, points, state="running"):
        path = write_master(self.db / name, points=points)
        os.utime(path, None)
        self.w._on_broker_message({"wrote": str(path), "uid": uid, "scan_id": 1,
                                   "points": points, "state": state})
        self.settle()
        return path

    def settle(self):
        if self.w._relist_timer.isActive():
            self.w._relist_timer.stop()
            self.w._reload_file_list()
        APP.processEvents()

    def rows(self):
        table = self.w.file_table
        return [(table.item(r, 0).text(), table.item(r, 0).data(sv.ROW_KEY_ROLE)[:3])
                for r in range(table.rowCount())]

    def selected(self):
        return [p.name for p in self.w._selected_paths()]

    def live_points(self):
        # Only the live scan is selected here, so it is the first curve; a
        # single scan's legend names the field alone.
        lines = self.w.curve_ax.lines
        return len(lines[0].get_xdata()) if lines else 0

    def close(self):
        self.w._broker = None
        self.w.close()


def test_the_live_scan_joins_the_scans_already_picked():
    with Sandbox() as d:
        disk, db = d / "disk", d / "db"
        write_master(disk / "s_00001_master.hdf", points=7)
        write_master(disk / "s_00002_master.hdf", points=7)
        win = Window(disk, db)
        win.w.select_scans([2])
        win.wrote("s_00004_master.hdf", "now", 3)
        assert win.rows() == [("00001", "s_0"), ("00002", "s_0"), ("▶ 00004", "\0li")]
        assert win.selected() == ["s_00004_master.hdf", "s_00002_master.hdf"]
        assert win.w._y_is_auto
        win.w._set_y_fields(["lambda250k_stats1_total"])
        APP.processEvents()
        labels = [line.get_label() for line in win.w.curve_ax.lines]
        assert labels == ["s_00004_master.hdf (live): lambda250k_stats1_total",
                          "s_00002_master.hdf: lambda250k_stats1_total"]
        win.close()


def test_new_points_redraw_without_losing_the_zoom():
    with Sandbox() as d:
        disk, db = d / "disk", d / "db"
        write_master(disk / "s_00001_master.hdf", points=7)
        win = Window(disk, db)
        win.wrote("s_00004_master.hdf", "now", 3)
        win.w._set_y_fields(["lambda250k_stats1_total"])
        APP.processEvents()
        assert win.live_points() == 3
        win.wrote("s_00004_master.hdf", "now", 6)
        assert win.live_points() == 6
        win.w.curve_ax.set_xlim(10.2, 10.6)
        win.wrote("s_00004_master.hdf", "now", 9)
        assert win.live_points() == 9
        assert tuple(win.w.curve_ax.get_xlim()) == (10.2, 10.6)
        assert win.rows()[-1] == ("▶ 00004", "\0li")
        win.close()


def test_the_next_scan_takes_over_the_live_row():
    with Sandbox() as d:
        disk, db = d / "disk", d / "db"
        write_master(disk / "s_00001_master.hdf", points=7)
        win = Window(disk, db)
        win.w.select_scans([1])
        win.wrote("s_00004_master.hdf", "now", 5, state="success")
        assert win.selected() == ["s_00004_master.hdf", "s_00001_master.hdf"]
        win.wrote("s_00005_master.hdf", "next", 2)
        # still comparing the current scan with scan 1; only it is listed
        assert win.selected() == ["s_00005_master.hdf", "s_00001_master.hdf"]
        assert win.rows() == [("00001", "s_0"), ("▶ 00005", "\0li")]
        win.close()


def test_stopping_leaves_the_directory_as_it_was():
    with Sandbox() as d:
        disk, db = d / "disk", d / "db"
        write_master(disk / "s_00001_master.hdf", points=7)
        win = Window(disk, db)
        win.w.select_scans([1])
        win.wrote("s_00004_master.hdf", "now", 5)
        win.w._broker = None
        win.w._stop_following()
        assert win.rows() == [("00001", "s_0")]
        assert win.selected() == ["s_00001_master.hdf"]
        win.close()
