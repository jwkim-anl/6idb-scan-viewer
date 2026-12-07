"""Bluesky runs read from databroker, written out as master files.

Everything in this package reads a ``*_master.hdf``. A scan still running has
none yet -- the NeXus writer only writes when the stop document arrives -- so
the current scan exists only in the database. This turns a run's documents into
a file laid out the way that writer lays one out, which every reader here
already understands:

- ``entry/instrument/bluesky/streams/<stream>/<field>/`` holding ``value``,
  ``EPOCH`` (that field's own timestamps) and ``time`` (seconds since its
  first), and for the baseline ``value_start`` / ``value_end`` too;
- ``entry/instrument/bluesky/metadata/<key>``: the start document, with
  anything structured stored as YAML text, as the writer does.

Detector images are not copied. They are external to the documents, and the
image file is found again from the start document's recorded detector path.

Turning documents into a file needs numpy, h5py and PyYAML only. databroker
is imported by :func:`follow` alone, so the module imports without it. The
viewers' environment usually has no databroker, so the scan browser runs
this as a helper process under a Python that does::

    python -m da6idb.broker --catalog 6idb --out DIR --follow 2

which prints one JSON object per line on stdout: ``{"status": ...}`` while
starting, ``{"wrote": path, ...}`` each time the file changes and
``{"error": ...}`` when something fails. Without ``--follow`` it writes one
run and exits, which is also the way to fetch one by hand.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

STREAMS_PATH = "entry/instrument/bluesky/streams"
METADATA_PATH = "entry/instrument/bluesky/metadata"

# Marks a file as written here, so pruning never touches anything else.
SOURCE_ATTR = "da6idb_source"
SOURCE_VALUE = "databroker"

# How many runs to keep in the output folder. Each is a few hundred kB; the
# folder is a working copy of the database, not an archive.
KEEP_RUNS = 50

DEFAULT_CATALOG = "6idb"
# Seconds between looks. A look that finds nothing new is a handful of small
# queries (see LiveRun), so this can be short enough to keep up with a scan
# taking a point a second.
DEFAULT_INTERVAL = 0.25

# The state a run is in when it has no stop document yet.
RUNNING = "running"

_NUMERIC = ("number", "integer", "boolean")


def default_out_dir(catalog: str = DEFAULT_CATALOG) -> Path:
    """Where fetched runs are written unless told otherwise.

    The local temporary directory, not the home directory: a followed scan
    is rewritten with every point, and home is usually a network mount. The
    viewer reading it runs on the same machine.
    """
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER", "user")
    return Path(tempfile.gettempdir()) / f"da6idb-{user}" / "databroker" / catalog


# -- documents -> one run ---------------------------------------------------

def _new_stream() -> dict:
    return {"keys": {}, "data": {}, "stamps": {}, "hints": {}, "object_keys": {}}


def _as_page(event: dict) -> dict:
    """One event as a single-row event page."""
    return {
        "time": [event["time"]],
        "data": {k: [v] for k, v in event["data"].items()},
        "timestamps": {k: [v] for k, v in event.get("timestamps", {}).items()},
    }


def collect(documents) -> dict:
    """Gather ``(name, doc)`` pairs into the start, the stop and each stream.

    Returns ``{"start", "stop", "streams"}``, where each stream is
    ``{"keys": {field: data_key}, "data": {field: [...]}, "stamps": {...}}``
    plus the descriptors' ``hints`` and ``object_keys``.
    ``stop`` is ``None`` while the run is still going. External fields (the
    detector images) are skipped: only their datum ids are in the documents.
    A stream split over several descriptors is merged under its name.
    """
    start = stop = None
    descriptors: dict[str, dict] = {}
    streams: dict[str, dict] = {}
    for name, doc in documents:
        if name == "start":
            start = doc
        elif name == "stop":
            stop = doc
        elif name == "descriptor":
            descriptors[doc["uid"]] = doc
            stream = streams.setdefault(doc.get("name", "primary"), _new_stream())
            for key, spec in doc.get("data_keys", {}).items():
                stream["keys"].setdefault(key, spec)
            # Kept for telling detectors from positioners, as the writer does.
            for part in ("hints", "object_keys"):
                for key, value in (doc.get(part) or {}).items():
                    stream[part].setdefault(key, value)
        elif name in ("event", "event_page"):
            descriptor = descriptors.get(doc.get("descriptor"))
            if descriptor is None:
                continue
            page = doc if name == "event_page" else _as_page(doc)
            stream = streams[descriptor.get("name", "primary")]
            times = list(page["time"])
            for key, spec in descriptor.get("data_keys", {}).items():
                if spec.get("external"):
                    continue
                values = page["data"].get(key)
                if values is None:
                    continue
                stream["data"].setdefault(key, []).extend(values)
                stamps = page.get("timestamps", {}).get(key) or times
                stream["stamps"].setdefault(key, []).extend(stamps)
    if start is None:
        raise ValueError("the run has no start document")
    return {"start": start, "stop": stop, "streams": streams}


def run_state(run: dict) -> str:
    """``running`` until the stop document is in, then its exit status."""
    stop = run.get("stop")
    return RUNNING if stop is None else str(stop.get("exit_status", "unknown"))


def point_count(run: dict) -> int:
    """Events in the primary stream so far."""
    primary = run["streams"].get("primary")
    if not primary or not primary["data"]:
        return 0
    return max(len(values) for values in primary["data"].values())


def master_name(start: dict) -> str:
    """The file name the run's own master will have, or one made from its scan id.

    The start document records where the writer will put the master
    (``master_file_path``), so the copy is named the same and sorts, numbers
    and labels exactly like the real file will.
    """
    recorded = start.get("master_file_path")
    if isinstance(recorded, str) and recorded.strip():
        name = Path(recorded.strip()).name
        if name.endswith(("_master.hdf", "_master.h5", "_master.hdf5")):
            return name
    scan_id = start.get("scan_id")
    if isinstance(scan_id, int):
        return f"scan_{scan_id:05d}_master.hdf"
    return f"run_{str(start.get('uid', 'unknown'))[:8]}_master.hdf"


# -- one run -> a master file ----------------------------------------------

def _text(value) -> str:
    return value if isinstance(value, str) else str(value)


def _values(values: list, spec: dict) -> np.ndarray | None:
    """The column as an array h5py can store, or None if it cannot be one."""
    dtype = spec.get("dtype")
    try:
        if dtype == "string":
            return np.array([_text(v) for v in values], dtype=h5py.string_dtype())
        if dtype in _NUMERIC and not spec.get("shape"):
            return np.array([np.nan if v is None else v for v in values], dtype=float)
        array = np.asarray(values)
        if array.dtype == object:
            return None
        return array
    except (TypeError, ValueError):
        return None


def _missing_like(array: np.ndarray):
    """A stand-in for a reading not taken yet: NaN, or empty text."""
    if array.dtype.kind in "fc":
        return np.full(array.shape[1:], np.nan)
    if array.dtype.kind in "iub":
        return np.full(array.shape[1:], np.nan, dtype=float)
    return ""


def signal_roles(stream: dict, start: dict) -> dict[str, str]:
    """``{field: "detector" | "positioner"}`` for the fields the plan was given.

    apstools' ``get_stream_data_map``, which the NeXus writer uses: each
    detector and motor named in the start document claims its hinted fields,
    or failing those every field of the object, or itself if it is a field.
    The first to claim a field keeps it.
    """
    roles: dict[str, str] = {}
    for role, names in (("detector", start.get("detectors") or []),
                        ("positioner", start.get("motors") or [])):
        for name in names:
            fields = (stream["hints"].get(name) or {}).get("fields") or []
            if not fields:
                fields = stream["object_keys"].get(name) or (
                    [name] if name in stream["keys"] else [])
            for field in fields:
                roles.setdefault(field, role)
    return roles


def _signal_type(name: str, spec: dict, roles: dict[str, str]) -> str | None:
    """detector or positioner, decided the way apstools' writer does, else None.

    The writer leaves the attribute off most fields it cannot place, and
    :func:`da6idb.scan.describe_fields` then judges them by device and PV.
    Writing ``other`` instead would override that judgement, which against
    the beamline's own masters gets several fields wrong.
    """
    if name in roles:
        return roles[name]
    # A PV name ending in a scaler channel is a counter whoever owns it.
    if str(spec.get("source", "")).find(".S") > 0:
        return "detector"
    return None


def _value_attrs(dataset, name: str, spec: dict):
    dataset.attrs["long_name"] = name
    dataset.attrs["units"] = _text(spec.get("units") or "")
    dataset.attrs["source"] = _text(spec.get("source") or "")
    if spec.get("dtype") != "string":
        for key in ("precision", "lower_ctrl_limit", "upper_ctrl_limit"):
            if spec.get(key) is not None:
                try:
                    dataset.attrs[key] = spec[key]
                except TypeError:
                    pass


def _write_field(group, name: str, spec: dict, values: list, stamps: list,
                 stream: str, roles: dict[str, str]) -> bool:
    if stream != "baseline":
        # Everything outside the baseline is read as a float column, so only
        # numeric scalars can go there.
        if spec.get("dtype") not in _NUMERIC or spec.get("shape"):
            return False
    array = _values(values, spec)
    if array is None or array.shape[0] == 0:
        return False
    sub = group.create_group(name)
    sub.attrs["NX_class"] = "NXdata"
    sub.attrs["signal"] = "value"
    sub.attrs["axes"] = ["time"]
    value = sub.create_dataset("value", data=array)
    _value_attrs(value, name, spec)
    if stream == "primary":
        kind = _signal_type(name, spec, roles)
        if kind is not None:
            sub.attrs["signal_type"] = kind
            value.attrs["signal_type"] = kind
    if stream == "baseline":
        # The baseline is read once before the scan and once after it. While
        # the scan runs only the first is in, and "after" must not pretend
        # to be the same reading.
        end = array[-1] if array.shape[0] >= 2 else _missing_like(array)
        for key, item in (("value_start", array[0]), ("value_end", end)):
            dataset = sub.create_dataset(key, data=item)
            _value_attrs(dataset, name, spec)
    epoch = np.asarray(stamps[: array.shape[0]], dtype=float)
    dataset = sub.create_dataset("EPOCH", data=epoch)
    dataset.attrs["units"] = "s"
    dataset.attrs["long_name"] = "epoch time (s)"
    first = float(epoch[0]) if epoch.size else 0.0
    dataset = sub.create_dataset("time", data=epoch - first)
    dataset.attrs["units"] = "s"
    dataset.attrs["long_name"] = "time since first data (s)"
    dataset.attrs["start_time"] = str(first)
    dataset.attrs["start_time_iso"] = datetime.datetime.fromtimestamp(first).isoformat()
    return True


def _write_metadata(group, start: dict):
    import yaml

    group.create_dataset("run_start_uid", data=_text(start.get("uid", "")))
    for key, value in start.items():
        if value is None:
            continue
        if isinstance(value, (dict, list, tuple)):
            dataset = group.create_dataset(key, data=yaml.dump(value))
            dataset.attrs["text_format"] = "yaml"
        elif isinstance(value, (bool, int, float, np.number)):
            group.create_dataset(key, data=value)
        else:
            group.create_dataset(key, data=_text(value))


def _iso(stamp) -> str:
    try:
        return datetime.datetime.fromtimestamp(float(stamp)).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _write_skeleton(f, run: dict, skip=()):
    """Everything about *run* but the streams in *skip*, into open file *f*."""
    start, stop = run["start"], run["stop"]
    entry = f.create_group("entry")
    entry.attrs["NX_class"] = "NXentry"
    entry.attrs[SOURCE_ATTR] = SOURCE_VALUE
    entry.attrs["exit_status"] = run_state(run)
    entry.create_dataset("start_time", data=_iso(start.get("time")))
    if stop is not None:
        entry.create_dataset("end_time", data=_iso(stop.get("time")))
    entry.create_dataset("plan_name", data=_text(start.get("plan_name", "")))
    bluesky = f.require_group("entry/instrument/bluesky")
    bluesky.attrs["NX_class"] = "NXnote"
    bluesky.create_dataset("uid", data=_text(start.get("uid", "")))
    bluesky.create_dataset("plan_name", data=_text(start.get("plan_name", "")))
    metadata = f.create_group(METADATA_PATH)
    metadata.attrs["NX_class"] = "NXnote"
    _write_metadata(metadata, start)
    streams = f.create_group(STREAMS_PATH)
    streams.attrs["NX_class"] = "NXnote"
    for name, stream in run["streams"].items():
        if name not in skip:
            _write_stream(streams, name, stream, start)


def _write_stream(streams, stream_name: str, stream: dict, start: dict):
    group = streams.create_group(stream_name)
    group.attrs["NX_class"] = "NXnote"
    roles = signal_roles(stream, start)
    for name, spec in stream["keys"].items():
        if spec.get("external") or name not in stream["data"]:
            continue
        _write_field(group, name, spec, stream["data"][name],
                     stream["stamps"][name], stream_name, roles)


def write_master(run: dict, path: Path) -> Path:
    """Write *run* (from :func:`collect`) to *path* as a master file.

    Written beside the target and then renamed over it, so a reader polling
    the file sees the old run or the new one, never half of either.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with h5py.File(partial, "w") as f:
        _write_skeleton(f, run)
    os.replace(partial, path)
    return path


class MasterWriter:
    """Writes one growing run over and over, paying only for what grew.

    Writing a master is mostly the baseline -- hundreds of fields, thousands
    of attributes, about a second -- and the start document's YAML, neither
    of which changes while the scan runs. So everything but the primary
    stream goes into a template once, rewritten only when something in it
    changes (the baseline's closing reading, the stop); each new point copies
    the template and adds the primary stream, in tens of milliseconds.
    """

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._key = None
        self._template: Path | None = None

    @staticmethod
    def _static_key(run: dict):
        others = tuple(sorted(
            (name, max((len(v) for v in stream["data"].values()), default=0))
            for name, stream in run["streams"].items() if name != "primary"))
        return run["start"].get("uid"), run_state(run), others

    def write(self, run: dict) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / master_name(run["start"])
        key = self._static_key(run)
        if key != self._key or self._template is None or not self._template.is_file():
            self.discard()
            self._template = path.with_name(path.name + ".template")
            with h5py.File(self._template, "w") as f:
                _write_skeleton(f, run, skip=("primary",))
            self._key = key
        partial = path.with_name(path.name + ".part")
        shutil.copyfile(self._template, partial)
        primary = run["streams"].get("primary")
        if primary is not None:
            with h5py.File(partial, "r+") as f:
                _write_stream(f[STREAMS_PATH], "primary", primary, run["start"])
        os.replace(partial, path)
        if run["stop"] is not None:
            self.discard()           # a finished run is not written again
        return path

    def discard(self):
        if self._template is not None:
            try:
                self._template.unlink()
            except OSError:
                pass
        self._template, self._key = None, None


def prune(directory: Path, keep: int = KEEP_RUNS) -> list[Path]:
    """Delete all but the *keep* newest runs written here. Returns what went."""
    ours = []
    for path in Path(directory).glob("*_master.*"):
        if path.suffix.lower() not in (".hdf", ".h5", ".hdf5"):
            continue                      # a template or a half-written file
        try:
            with h5py.File(path, "r") as f:
                if f["entry"].attrs.get(SOURCE_ATTR) != SOURCE_VALUE:
                    continue
            ours.append((path.stat().st_mtime, path))
        except (OSError, KeyError):
            continue
    ours.sort(reverse=True)
    removed = []
    for _mtime, path in ours[keep:]:
        try:
            path.unlink()
            removed.append(path)
        except OSError:
            pass
    return removed


# -- the database ------------------------------------------------------------

def _run_key(text: str):
    """``-1`` and ``308`` as integers (latest, scan id), anything else a uid."""
    return int(text) if re.fullmatch(r"-?\d+", text.strip()) else text.strip()


def fetch(catalog, key=-1) -> dict:
    """The run *key* names in a databroker v1 *catalog*, collected.

    ``fill="no"`` so the detector images are never opened: reading them
    needs the IOC's file and a decompression plugin, and nothing here uses
    them. The run's metadata is cached by databroker when first looked up,
    stop document included, so the state is taken from the documents, which
    are read afresh every time.
    """
    return collect(latest(catalog, key).documents(fill="no"))


# The intake drivers whose catalog is a plain MongoDB pair, which
# MongoCatalog can open without databroker.
MONGO_DRIVERS = ("bluesky-mongo-normalized-catalog",
                 "databroker._drivers.mongo_normalized.BlueskyMongoCatalog")


def catalog_dirs() -> list[Path]:
    """Where databroker looks for catalog YAML files, in its order.

    intake's search path: ``INTAKE_PATH``, then the user's data directory,
    then this environment's ``share/intake``.
    """
    dirs = [Path(p) for p in os.environ.get("INTAKE_PATH", "").split(os.pathsep) if p]
    data_home = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    dirs.append(Path(data_home) / "intake")
    dirs.append(Path(sys.prefix) / "share" / "intake")
    return dirs


def find_mongo_source(name: str) -> dict | None:
    """The MongoDB URIs catalog *name* is configured with, or None.

    None also for anything this cannot read the way intake would -- another
    driver, or a templated value -- which leaves it to databroker.
    """
    import yaml

    for directory in catalog_dirs():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.y*ml")):
            try:
                spec = yaml.safe_load(path.read_text()) or {}
                source = (spec.get("sources") or {}).get(name)
            except (OSError, yaml.YAMLError, AttributeError):
                continue
            if not isinstance(source, dict):
                continue
            args = source.get("args") or {}
            uris = [args.get("metadatastore_db"), args.get("asset_registry_db")]
            if (source.get("driver") in MONGO_DRIVERS
                    and all(isinstance(u, str) and u and "{{" not in u for u in uris)):
                return {"metadatastore_db": uris[0], "asset_registry_db": uris[1]}
            return None
    return None


class MongoCatalog:
    """Just enough of databroker's MongoDB catalog for :class:`LiveRun`.

    Importing databroker takes eight to ten seconds -- it brings intake,
    dask, xarray and jsonschema with it -- against a fraction of a second for
    pymongo, and following a scan needs none of it: the same queries
    databroker's ``mongo_normalized`` driver makes, on the same database.
    """

    def __init__(self, metadatastore_db: str, asset_registry_db: str = ""):
        import pymongo

        client = pymongo.MongoClient(metadatastore_db, serverSelectionTimeoutMS=10000)
        database = client.get_database()
        database.command("ping")         # fail here, not on the first look
        self._query = {}
        self._run_start_collection = database.get_collection("run_start")
        self._run_stop_collection = database.get_collection("run_stop")
        self._event_descriptor_collection = database.get_collection("event_descriptor")
        self._event_collection = database.get_collection("event")

    def _get_run_stop(self, run_start_uid):
        return self._run_stop_collection.find_one(
            {"run_start": run_start_uid}, {"_id": False})

    def _get_event_descriptors(self, run_start_uid):
        return list(self._event_descriptor_collection.find(
            {"run_start": run_start_uid}, {"_id": False}, sort=[("time", 1)]))

    def _get_event_count(self, descriptor_uid):
        return self._event_collection.count_documents({"descriptor": descriptor_uid})

    def _get_event_cursor(self, descriptor_uid, skip=0):
        return self._event_collection.find(
            {"descriptor": descriptor_uid}, {"_id": False},
            sort=[("time", 1)], skip=skip)


def open_catalog(name: str, quick: bool = False):
    """The catalog called *name*.

    *quick* opens a plain MongoDB catalog with pymongo alone, which is all
    following needs and takes about a second where importing databroker
    takes ten. Anything else, or a catalog it cannot read that way, is
    opened by databroker.
    """
    if quick:
        source = find_mongo_source(name)
        if source is not None:
            return MongoCatalog(**source)
    import databroker

    return databroker.catalog[name]


def latest(catalog, key=-1):
    """The run *key* names, read afresh from the database.

    databroker v1 builds a run object once -- its descriptors and its stop
    document included -- and keeps it in a cache by uid, so asking again for
    ``catalog[-1]`` hands back that same snapshot. A scan first seen before
    its first point would then stay empty, and never finish, however long it
    is watched. Emptying the cache first makes every look a new read; it
    costs two small queries.
    """
    entries = getattr(catalog, "_entries", None)
    clear = getattr(entries, "cache_clear", None)
    if callable(clear):
        clear()
    return catalog[key]


class LiveRun:
    """The newest run in a MongoDB-backed catalog, kept up to date cheaply.

    Rebuilding a databroker run and reading all its documents takes most of
    a second, which is several points behind a fast scan. This asks MongoDB
    directly, through the catalog's own accessors, for what it has not seen:
    the newest start document, new descriptors, how many events each holds,
    only the events past those already read, and the stop. A look that finds
    nothing new costs a few small queries.

    The accessors are databroker v1's ``mongo_normalized`` internals, so
    :meth:`supported` says whether a catalog has them; :class:`Snapshots`
    does the same job slowly through the public API for one that does not.
    """

    _NEEDS = ("_run_start_collection", "_get_event_descriptors",
              "_get_event_count", "_get_event_cursor", "_get_run_stop")

    def __init__(self, catalog):
        self.catalog = catalog
        self._reset(None)

    @classmethod
    def supported(cls, catalog) -> bool:
        return all(hasattr(catalog, name) for name in cls._NEEDS)

    def _reset(self, start):
        self.start = start
        self.uid = None if start is None else start["uid"]
        self.descriptors: list[dict] = []
        self.events: dict[str, list] = {}
        self.stop = None

    def poll(self) -> bool:
        """Catch up with the database. Returns whether anything changed."""
        catalog = self.catalog
        start = catalog._run_start_collection.find_one(
            getattr(catalog, "_query", None) or {}, {"_id": False},
            sort=[("time", -1)])
        if start is None:
            return False
        changed = False
        if start["uid"] != self.uid:
            self._reset(start)
            changed = True
        if self.stop is not None:
            return changed
        # The stop first: once it is in, so is every event before it, so
        # reading the events after it cannot miss the last ones.
        stop = catalog._get_run_stop(self.uid)
        for descriptor in catalog._get_event_descriptors(self.uid):
            if descriptor["uid"] not in self.events:
                self.descriptors.append(descriptor)
                self.events[descriptor["uid"]] = []
                changed = True
        for descriptor in self.descriptors:
            have = self.events[descriptor["uid"]]
            if catalog._get_event_count(descriptor["uid"]) > len(have):
                have.extend(catalog._get_event_cursor(descriptor["uid"], skip=len(have)))
                changed = True
        if stop is not None:
            self.stop = stop
            changed = True
        return changed

    def documents(self):
        yield "start", self.start
        for descriptor in self.descriptors:
            yield "descriptor", descriptor
        for descriptor in self.descriptors:
            for event in self.events[descriptor["uid"]]:
                yield "event", event
        if self.stop is not None:
            yield "stop", self.stop


class Snapshots:
    """:class:`LiveRun`'s job through the public API: every look rereads."""

    def __init__(self, catalog):
        self.catalog = catalog
        self._docs: list = []
        self._seen = None

    def poll(self) -> bool:
        run = latest(self.catalog)
        uid = run.metadata["start"]["uid"]
        if self._seen is not None and self._seen[0] == uid and self._seen[2] != RUNNING:
            return False                   # finished: nothing more will come
        docs = list(run.documents(fill="no"))
        data = collect(docs)
        seen = (uid, point_count(data), run_state(data))
        if seen == self._seen:
            return False
        self._docs, self._seen = docs, seen
        return True

    def documents(self):
        return iter(self._docs)


def follow(catalog, out_dir: Path, interval: float | None, emit,
           key=-1, keep: int = KEEP_RUNS, polls: int | None = None) -> int:
    """Write the run *key* names, and with *interval* keep it up to date.

    Following always tracks the latest run, rewriting its file as points
    arrive and starting a new file when the next run begins. A finished run
    is not read again. *polls* stops after that many looks, for testing;
    otherwise it runs until the process that started it is gone. Returns a
    process exit status.
    """
    out_dir = Path(out_dir)
    if interval is None:
        try:
            data = fetch(catalog, key)
            path = write_master(data, out_dir / master_name(data["start"]))
            emit(_wrote(path, data, True))
            return 0
        except Exception as exc:  # noqa: BLE001 - reported, whatever it is
            emit({"error": f"{type(exc).__name__}: {exc}"})
            return 1

    source = LiveRun(catalog) if LiveRun.supported(catalog) else Snapshots(catalog)
    writer = MasterWriter(out_dir)
    parent = os.getppid()
    uid = None
    looked = 0
    while True:
        try:
            if source.poll():
                data = collect(source.documents())
                new_run = data["start"]["uid"] != uid
                uid = data["start"]["uid"]
                path = writer.write(data)
                if new_run:
                    prune(out_dir, keep)
                emit(_wrote(path, data, new_run))
        except Exception as exc:  # noqa: BLE001 - keep following
            emit({"error": f"{type(exc).__name__}: {exc}"})
        looked += 1
        if polls is not None and looked >= polls:
            return 0
        # Orphaned: the viewer that started this has gone without stopping
        # it, so nobody is reading what gets written.
        if os.getppid() != parent:
            return 0
        time.sleep(interval)


def _wrote(path: Path, data: dict, new_run: bool) -> dict:
    return {"wrote": str(path), "uid": data["start"].get("uid"),
            "scan_id": data["start"].get("scan_id"),
            "points": point_count(data), "state": run_state(data),
            "new_run": new_run}


def _emit(message: dict):
    print(json.dumps(message), flush=True)


def main(argv=None) -> int:
    """The command line: fetch a run into a folder, or keep following."""
    parser = argparse.ArgumentParser(
        prog="python -m da6idb.broker",
        description="Write bluesky runs from databroker as master files.",
    )
    parser.add_argument("--catalog", default=DEFAULT_CATALOG,
                        help="databroker catalog name (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder to write into (default: a per-user cache)")
    parser.add_argument("--run", default="-1",
                        help="which run without --follow: -1 for the latest, "
                             "a scan id, or a uid (default: %(default)s)")
    parser.add_argument("--follow", type=float, metavar="SECONDS", nargs="?",
                        const=DEFAULT_INTERVAL, default=None,
                        help="keep following the latest run, checking every "
                             "SECONDS (default %(const)s)")
    parser.add_argument("--keep", type=int, default=KEEP_RUNS,
                        help="runs to keep in the folder (default: %(default)s)")
    args = parser.parse_args(argv)
    out = args.out or default_out_dir(args.catalog)
    interval = None if args.follow is None else max(0.05, args.follow)
    _emit({"status": "connecting", "catalog": args.catalog})
    try:
        catalog = open_catalog(args.catalog, quick=interval is not None)
    except Exception as exc:  # noqa: BLE001 - reported, whatever it is
        _emit({"error": f"cannot open catalog {args.catalog!r}: "
                        f"{type(exc).__name__}: {exc}", "fatal": True})
        return 2
    _emit({"status": "connected", "catalog": args.catalog,
           "python": sys.executable, "via": type(catalog).__name__})
    try:
        return follow(catalog, out, interval, _emit, key=_run_key(args.run),
                      keep=args.keep)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
