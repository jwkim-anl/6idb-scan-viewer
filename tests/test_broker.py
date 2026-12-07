"""A databroker run, written as a master file, reads like one from the writer.

No databroker and no database: the documents are made here, in the shapes
databroker v1 hands them out (event pages, an external image field), and the
catalog is a stand-in whose run grows between polls the way a running scan's
does.
"""

import os

import h5py
import numpy as np
import pytest
from helpers import Sandbox

pytest.importorskip("yaml")  # the start document is stored as YAML text

from da6idb import broker
from da6idb import scan as sv

T0 = 1.79e9


def documents(points=5, finished=True, uid="run-a", scan_id=17, baseline_after=None):
    """The documents of a one-motor scan of *points* points so far."""
    if baseline_after is None:
        baseline_after = finished
    start = {
        "uid": uid, "time": T0, "scan_id": scan_id, "plan_name": "rel_scan",
        "detectors": ["scaler", "lambda250k"], "motors": ["psic_eta"],
        "num_points": 5, "hints": {"dimensions": [[["psic_eta"], "primary"]]},
        "master_file_path": f"exp/tise2_{scan_id:05d}_master.hdf",
        "detectors_file_full_path": {"lambda250k": "/nowhere/tise2.h5"},
        "unset": None,
    }
    primary = {
        "uid": f"{uid}-p", "name": "primary", "run_start": uid,
        "data_keys": {
            "psic_eta": {"dtype": "number", "shape": [], "source": "PV:m17.RBV",
                         "units": "deg", "precision": 4,
                         "lower_ctrl_limit": -5.0, "upper_ctrl_limit": 30.0},
            "Ion Chamber 4": {"dtype": "number", "shape": [], "source": "PV:scaler1.S5"},
            "scaler_time": {"dtype": "number", "shape": [], "source": "PV:scaler1.T"},
            "lambda250k_stats1_total": {"dtype": "number", "shape": [],
                                        "source": "PV:Stats1:Total_RBV"},
            "lambda250k_image": {"dtype": "array", "shape": [1, 8, 8],
                                 "external": "FILESTORE:", "source": "PV:cam"},
            "label": {"dtype": "string", "shape": [], "source": "SIM:label"},
        },
        "hints": {"lambda250k": {"fields": ["lambda250k_stats1_total"]},
                  "psic_eta": {"fields": ["psic_eta"]}},
        "object_keys": {"scaler": ["Ion Chamber 4", "scaler_time"],
                        "lambda250k": ["lambda250k_stats1_total", "lambda250k_image"]},
    }
    baseline = {
        "uid": f"{uid}-b", "name": "baseline", "run_start": uid,
        "data_keys": {
            "psic_h": {"dtype": "number", "shape": [], "source": "PY:psic_h"},
            "slit_mode": {"dtype": "string", "shape": [], "source": "PV:mode"},
            "ub": {"dtype": "array", "shape": [2], "source": "PY:ub"},
        },
    }
    docs = [("start", start), ("descriptor", baseline), ("descriptor", primary)]

    def baseline_event(seq, h):
        return ("event", {"descriptor": baseline["uid"], "seq_num": seq,
                          "time": T0 + seq * 100,
                          "data": {"psic_h": h, "slit_mode": "open", "ub": [1.0, 2.0]},
                          "timestamps": {"psic_h": T0, "slit_mode": T0, "ub": T0}})

    docs.append(baseline_event(1, 0.5))
    times = list(T0 + 1 + np.arange(points, dtype=float))
    eta = list(np.linspace(-1.0, 1.0, 5)[:points])
    counts = [10.0 * (i + 1) for i in range(points)]
    # Two pages, as the catalog hands them out.
    for part in (slice(0, 2), slice(2, points)):
        n = len(times[part])
        if not n:
            continue
        docs.append(("event_page", {
            "descriptor": primary["uid"], "time": times[part],
            "seq_num": list(range(1, n + 1)),
            "data": {"psic_eta": eta[part],
                     "Ion Chamber 4": [100.0] * n,
                     "scaler_time": [1.0] * n,
                     "lambda250k_stats1_total": counts[part],
                     "lambda250k_image": ["datum-id"] * n,
                     "label": ["x"] * n},
            "timestamps": {k: [t + 0.25 for t in times[part]]
                           for k in primary["data_keys"]},
        }))
    if baseline_after:
        docs.append(baseline_event(2, 0.75))
    if finished:
        docs.append(("stop", {"run_start": uid, "time": T0 + 50,
                              "exit_status": "success"}))
    return docs


def written(d, docs, name="s_00017_master.hdf"):
    return broker.write_master(broker.collect(docs), d / name)


def test_the_readers_see_a_scan():
    with Sandbox() as d:
        master = written(d, documents())
        info = sv.read_scan_info(master)
        assert info["is_scan"] and info["plan"] == "rel_scan"
        assert info["points"] == "5" and info["motors"] == ["psic_eta"]
        assert info["hints"]["dimensions"] == ["psic_eta"]
        assert info["ranges"] == [("psic_eta", -1.0, 1.0, 5)]
        assert info["count_time"] == 1.0
        assert info["uid"] == "run-a"
        fields = sv.stream_fields(master, "primary")
        assert sv.scan_x_field(master, fields) == "psic_eta"
        data = sv.read_primary(master, ["psic_eta", "lambda250k_stats1_total",
                                        sv.EPOCH_FIELD, sv.INDEX_FIELD])
        assert np.allclose(data["psic_eta"], np.linspace(-1, 1, 5))
        assert np.allclose(data["lambda250k_stats1_total"], [10, 20, 30, 40, 50])
        # EPOCH is a field's own timestamps, not the event time
        assert data[sv.EPOCH_FIELD][0] == pytest.approx(T0 + 1.25)
        assert np.array_equal(data[sv.INDEX_FIELD], np.arange(5.0))


def test_images_and_text_stay_out_of_the_primary_stream():
    with Sandbox() as d:
        master = written(d, documents())
        fields = sv.stream_fields(master, "primary")
        # the image is external and the label is text: neither is a column
        assert "lambda250k_image" not in fields and "label" not in fields
        assert "Ion Chamber 4" in fields


def test_baseline_before_and_after():
    with Sandbox() as d:
        master = written(d, documents())
        baseline = sv.read_baseline(master)
        assert baseline["psic_h"] == (0.5, 0.75)
        assert baseline["slit_mode"] == ("open", "open")
        assert baseline["ub"][0].startswith("array(2,)")


def test_a_running_scan_has_no_after_yet():
    with Sandbox() as d:
        master = written(d, documents(points=3, finished=False))
        before, after = sv.read_baseline(master)["psic_h"]
        assert before == 0.5 and np.isnan(after)
        assert sv.read_baseline(master)["slit_mode"] == ("open", "")
        with h5py.File(master, "r") as f:
            assert f["entry"].attrs["exit_status"] == broker.RUNNING
            assert "end_time" not in f["entry"]
        assert sv.read_primary(master, ["psic_eta"])["psic_eta"].size == 3


def test_roles_follow_the_writer():
    with Sandbox() as d:
        master = written(d, documents())
        with h5py.File(master, "r") as f:
            primary = f[sv.PRIMARY_PATH]
            kinds = {name: primary[name].attrs.get("signal_type")
                     for name in primary}
        assert kinds["psic_eta"] == "positioner"
        assert kinds["lambda250k_stats1_total"] == "detector"   # hinted
        assert kinds["scaler_time"] == "detector"               # object field
        # nothing claims it and its PV is not a scaler channel: left for
        # describe_fields to judge, as the writer leaves it
        assert set(kinds) == {"psic_eta", "Ion Chamber 4", "scaler_time",
                              "lambda250k_stats1_total"}


def test_metadata_is_the_start_document():
    with Sandbox() as d:
        master = written(d, documents())
        with h5py.File(master, "r") as f:
            meta = f[sv.METADATA_PATH]
            assert "unset" not in meta
            assert meta["scan_id"][()] == 17
            assert meta["detectors_file_full_path"].attrs["text_format"] == "yaml"


def test_the_copy_is_named_like_the_real_master():
    start = {"uid": "abcdef0123", "scan_id": 9,
             "master_file_path": "exp/tise2_00009_master.hdf"}
    assert broker.master_name(start) == "tise2_00009_master.hdf"
    assert broker.master_name({"uid": "abcdef0123", "scan_id": 9}) == "scan_00009_master.hdf"
    assert broker.master_name({"uid": "abcdef0123"}) == "run_abcdef01_master.hdf"


def test_no_start_document_is_an_error():
    with pytest.raises(ValueError):
        broker.collect([])


class FakeRun:
    """A run as databroker v1 builds it: its documents as they were then."""

    def __init__(self, docs, catalog):
        self.docs = list(docs)
        self.metadata = {"start": docs[0][1]}
        self.catalog = catalog

    def documents(self, fill):
        assert fill == "no"
        self.catalog.reads += 1
        return iter(self.docs)


class FakeEntries:
    def __init__(self):
        self.cache = {}

    def cache_clear(self):
        self.cache.clear()


class FakeCatalog:
    """The latest run, cached by uid the way databroker caches it.

    Before each look after the first, the next step of *script* changes what
    the database holds, as the RunEngine would. Without clearing the cache a
    look sees the run as it was when first asked for.
    """

    def __init__(self, runs, script=()):
        self.runs = [list(docs) for docs in runs]    # what the database holds
        self.script = list(script)
        self.looks = self.reads = 0
        self._entries = FakeEntries()

    def __getitem__(self, key):
        assert key == -1
        if self.looks and self.script:
            self.script.pop(0)(self)
        self.looks += 1
        docs = self.runs[-1]
        uid = docs[0][1]["uid"]
        if uid not in self._entries.cache:
            self._entries.cache[uid] = FakeRun(docs, self)
        return self._entries.cache[uid]


def grow(**kwargs):
    def step(catalog):
        catalog.runs[-1] = documents(**kwargs)
    return step


def begin(**kwargs):
    def step(catalog):
        catalog.runs.append(documents(**kwargs))
    return step


def unchanged(catalog):
    pass


def test_following_a_scan_through_to_the_next():
    with Sandbox() as d:
        messages = []
        # first seen before its first point: the case a cached run never leaves
        catalog = FakeCatalog([documents(points=0, finished=False)], [
            grow(points=2, finished=False),
            unchanged,
            grow(points=4, finished=False),
            grow(points=5),
            unchanged,
            begin(points=1, finished=False, uid="run-b", scan_id=18),
        ])
        broker.follow(catalog, d, 0.0, messages.append, polls=7)
        # written when something changed, and only then
        assert [(m["scan_id"], m["points"], m["state"], m["new_run"])
                for m in messages] == [
            (17, 0, broker.RUNNING, True),
            (17, 2, broker.RUNNING, False),
            (17, 4, broker.RUNNING, False),
            (17, 5, "success", False),
            (18, 1, broker.RUNNING, True),
        ]
        # read on every look while running, not again once it had finished
        assert catalog.reads == 6
        assert sorted(p.name for p in d.glob("*_master.hdf")) == [
            "tise2_00017_master.hdf", "tise2_00018_master.hdf"]
        assert sv.read_scan_info(d / "tise2_00017_master.hdf")["ranges"][0][3] == 5
        assert not list(d.glob("*.part"))


def test_each_look_reads_the_database_afresh():
    catalog = FakeCatalog([documents(points=1, finished=False)],
                          [grow(points=3, finished=False)])
    first = broker.latest(catalog)
    second = broker.latest(catalog)
    assert second is not first
    assert broker.point_count(broker.collect(second.documents(fill="no"))) == 3


def unpaged(docs):
    """The documents as MongoDB stores them: one event per page row."""
    for name, doc in docs:
        if name != "event_page":
            yield name, doc
            continue
        for i, stamp in enumerate(doc["time"]):
            yield "event", {"descriptor": doc["descriptor"], "time": stamp,
                            "seq_num": doc["seq_num"][i],
                            "data": {k: v[i] for k, v in doc["data"].items()},
                            "timestamps": {k: v[i] for k, v in doc["timestamps"].items()}}


class FakeMongo:
    """The catalog accessors LiveRun reads, over whatever *docs* holds now."""

    def __init__(self, *runs):
        self.runs = [list(unpaged(docs)) for docs in runs]
        self.events_read = 0
        self._query = {}
        outer = self

        class Starts:
            def find_one(self, query, projection, sort):
                assert sort == [("time", -1)]
                return dict(outer.runs[-1][0][1])

        self._run_start_collection = Starts()

    def set(self, docs):
        self.runs[-1] = list(unpaged(docs))

    def _of(self, kind, uid=None):
        for run in self.runs:
            for name, doc in run:
                if name == kind and (uid is None or doc.get("run_start", doc.get("descriptor")) == uid):
                    yield doc

    def _get_run_stop(self, uid):
        return next(self._of("stop", uid), None)

    def _get_event_descriptors(self, uid):
        return list(self._of("descriptor", uid))

    def _get_event_count(self, descriptor_uid):
        return sum(1 for _ in self._of("event", descriptor_uid))

    def _get_event_cursor(self, descriptor_uid, skip=0):
        events = list(self._of("event", descriptor_uid))[skip:]
        self.events_read += len(events)
        return iter(events)


def test_live_run_reads_only_what_is_new():
    mongo = FakeMongo(documents(points=0, finished=False))
    assert broker.LiveRun.supported(mongo)
    live = broker.LiveRun(mongo)
    assert live.poll()
    assert broker.point_count(broker.collect(live.documents())) == 0
    assert not live.poll()                       # nothing new
    mongo.set(documents(points=3, finished=False))
    assert live.poll()
    run = broker.collect(live.documents())
    assert broker.point_count(run) == 3 and run["stop"] is None
    read = mongo.events_read
    mongo.set(documents(points=5))               # two more points, then the end
    assert live.poll()
    run = broker.collect(live.documents())
    assert broker.point_count(run) == 5 and broker.run_state(run) == "success"
    assert mongo.events_read - read == 2 + 1     # two points and the closing baseline
    assert run["streams"]["baseline"]["data"]["psic_h"] == [0.5, 0.75]
    assert not live.poll()                       # finished: nothing asked again
    assert mongo.events_read - read == 3
    mongo.runs.append(list(unpaged(documents(points=1, finished=False, uid="b", scan_id=18))))
    assert live.poll() and live.uid == "b"


def test_following_through_live_run():
    with Sandbox() as d:
        mongo = FakeMongo(documents(points=0, finished=False))
        # each write lets the next change land; looks in between find nothing
        steps = iter([lambda: mongo.set(documents(points=2, finished=False)),
                      lambda: mongo.set(documents(points=5))])
        messages = []

        def emit(message):
            messages.append(message)
            next(steps, lambda: None)()
        broker.follow(mongo, d, 0.0, emit, polls=5)
        assert [(m["points"], m["state"]) for m in messages] == [
            (0, broker.RUNNING), (2, broker.RUNNING), (5, "success")]
        assert not list(d.glob("*.template")) and not list(d.glob("*.part"))


def test_the_quick_writer_writes_what_the_full_one_does():
    with Sandbox() as d:
        writer = broker.MasterWriter(d / "quick")
        for docs in (documents(points=2, finished=False), documents(points=4, finished=False),
                     documents(points=5)):
            run = broker.collect(docs)
            quick = writer.write(run)
            full = broker.write_master(run, d / "full" / quick.name)
            for stream in ("primary", "baseline"):
                fields = sv.stream_fields(full, stream)
                assert sv.stream_fields(quick, stream) == fields
            fields = sv.stream_fields(full, "primary")
            a, b = sv.read_primary(full, fields), sv.read_primary(quick, fields)
            assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)
            assert str(sv.read_baseline(full)) == str(sv.read_baseline(quick))
            assert sv.read_scan_info(full) == sv.read_scan_info(quick) or \
                {k: v for k, v in sv.read_scan_info(full).items() if k != "file"} == \
                {k: v for k, v in sv.read_scan_info(quick).items() if k != "file"}
        # finished: the template is gone
        assert not list((d / "quick").glob("*.template"))


def test_a_failed_look_is_reported_and_following_goes_on():
    class Broken:
        def __getitem__(self, key):
            raise ConnectionError("mongo went away")

    with Sandbox() as d:
        messages = []
        assert broker.follow(Broken(), d, 0.0, messages.append, polls=2) == 0
        assert [m["error"] for m in messages] == ["ConnectionError: mongo went away"] * 2
        # fetching once, it is a failure
        assert broker.follow(Broken(), d, None, messages.append) == 1


def test_pruning_keeps_the_newest_and_only_its_own():
    with Sandbox() as d:
        for n in range(4):
            path = written(d, documents(uid=f"u{n}", scan_id=n), f"r_{n:05d}_master.hdf")
            os.utime(path, (T0 + n, T0 + n))
        foreign = d / "theirs_00001_master.hdf"
        with h5py.File(foreign, "w") as f:
            f.create_group("entry")
        os.utime(foreign, (T0 - 10, T0 - 10))
        removed = broker.prune(d, keep=2)
        assert sorted(p.name for p in removed) == ["r_00000_master.hdf", "r_00001_master.hdf"]
        assert foreign.exists()


def test_the_catalog_file_is_found_where_databroker_looks(monkeypatch):
    with Sandbox() as d:
        first, second = d / "first", d / "second"
        first.mkdir()
        second.mkdir()
        (first / "other.yml").write_text(
            "sources:\n  elsewhere:\n    driver: bluesky-mongo-normalized-catalog\n"
            "    args: {metadatastore_db: 'mongodb://a/x', asset_registry_db: 'mongodb://a/x'}\n")
        (second / "6idb.yml").write_text(
            "sources:\n  6idb:\n    driver: bluesky-mongo-normalized-catalog\n"
            "    args:\n      metadatastore_db: mongodb://u:p@host/db\n"
            "      asset_registry_db: mongodb://u:p@host/db\n"
            "  templated:\n    driver: bluesky-mongo-normalized-catalog\n"
            "    args: {metadatastore_db: '{{ env(URI) }}', asset_registry_db: x}\n"
            "  tiled:\n    driver: tiled\n    args: {uri: 'http://h'}\n")
        monkeypatch.setenv("INTAKE_PATH", os.pathsep.join([str(first), str(second)]))
        assert broker.catalog_dirs()[:2] == [first, second]
        assert broker.find_mongo_source("6idb") == {
            "metadatastore_db": "mongodb://u:p@host/db",
            "asset_registry_db": "mongodb://u:p@host/db"}
        # left to databroker: not a plain MongoDB pair, or not there at all
        assert broker.find_mongo_source("templated") is None
        assert broker.find_mongo_source("tiled") is None
        assert broker.find_mongo_source("nosuch") is None
