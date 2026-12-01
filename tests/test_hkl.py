"""Pinning the reciprocal-space conversion: geometry in, H/K/L out."""

import dataclasses

import numpy as np
from pathlib import Path

from helpers import EXAMPLE_IMAGE, EXAMPLE_MASTER, Sandbox, check, have_example

from da6idb.hkl import convert as _c, geometry as hv


def test_geometry_sources_and_values():
    if not have_example():
        return
    g = hv.read_geometry(EXAMPLE_IMAGE)
    check("hkl/sources", g.sources)
    check("hkl/scalars", {
        "energy_kev": g.energy_kev, "distance": g.distance,
        "center_pixel": list(g.center_pixel), "detector_size": list(g.detector_size),
        "pixel_direction": list(g.pixel_direction),
        "sample_dirs": list(g.sample_dirs), "detector_dirs": list(g.detector_dirs),
        "primary_beam": list(g.primary_beam), "inplane": list(g.inplane),
        "surface": list(g.surface), "n_frames": g.n_frames,
        "frame_shape": list(g.frame_shape),
    })
    check("hkl/ub", g.ub)


def test_centre_pixel_matches_the_diffractometer():
    """The strongest check there is: our H/K/L against the instrument's own."""
    if not have_example():
        return
    import h5py
    g = hv.read_geometry(EXAMPLE_IMAGE)
    hxrd = _c.build_converter(g)
    row, column = (int(round(v)) for v in g.center_pixel)
    with h5py.File(EXAMPLE_MASTER) as f:
        pri = f["entry/instrument/bluesky/streams/primary"]
        theirs = {k: np.asarray(pri[f"psic_{k}"]["value"]) for k in "hkl"}
    worst = 0.0
    for frame in (0, 25, 50, 75, 100):
        ours = [np.asarray(a)[row, column] for a in _c.frame_hkl(g, hxrd, frame)]
        mine = np.array(ours, dtype=float)
        theirs_frame = np.array([theirs[k][frame] for k in "hkl"])
        worst = max(worst, float(np.max(np.abs(mine - theirs_frame))))
    # pinned loosely on purpose: this is a physics agreement, not a checksum
    assert worst < 5e-3, f"centre-pixel HKL drifted from the instrument: {worst}"
    check("hkl/centre_pixel_agreement_decimals", int(-np.floor(np.log10(worst))))


def test_frame_hkl_corners():
    if not have_example():
        return
    g = hv.read_geometry(EXAMPLE_IMAGE)
    hxrd = _c.build_converter(g)
    h, k, l = (np.asarray(a) for a in _c.frame_hkl(g, hxrd, 50))
    corners = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
    check("hkl/frame50_corners",
          [[float(h[r, c]), float(k[r, c]), float(l[r, c])] for r, c in corners])


def test_transmission_is_read_and_only_corrects_when_it_moves():
    if not have_example():
        return
    g = hv.read_geometry(EXAMPLE_IMAGE)
    check("hkl/transmission_source", g.sources.get("transmission"))
    check("hkl/transmission_varies", g.transmission_varies())
    check("hkl/transmission_normalise", g.normalize_transmission)
    check("hkl/frame_scale_constant_filter", [g.frame_scale(i) for i in (0, 10, 50)])


def test_setup_file_overrides_and_only_records_changes():
    if not have_example():
        return
    import shutil
    with Sandbox() as d:
        shutil.copy(EXAMPLE_MASTER, d); shutil.copy(EXAMPLE_IMAGE, d)
        image = d / EXAMPLE_IMAGE.name
        plain = hv.read_geometry(image)
        assert hv.read_setup(d) == {}
        # nothing changed -> nothing to write
        assert hv.setup_differences(plain) == {}
        plain.distance = 845.5
        changed = hv.setup_differences(plain)
        assert set(changed) == {"distance"}
        hv.write_setup(d, changed)
        again = hv.read_geometry(image)
        assert again.distance == 845.5
        assert again.sources["distance"] == "setup"
        assert again.sources["ub"] == "master"       # untouched by the override
        # and the fingerprint must notice
        from da6idb.hkl import grid as hg
        assert hg.geometry_fingerprint(again) != hg.geometry_fingerprint(
            hv.read_geometry(image, use_setup=False))


def test_conversion_reduces_to_the_brightest():
    if not have_example():
        return
    g = hv.read_geometry(EXAMPLE_IMAGE)
    cloud = _c.convert(g, first=0, last=4, step=2, threshold=100, max_points=5000)
    assert cloud.points.shape[0] <= 5000
    assert cloud.points.shape[0] == cloud.intensity.size
    assert float(cloud.intensity.min()) > 100
    check("hkl/cloud_shape", [int(cloud.points.shape[0]), int(cloud.frames_used)])
    check("hkl/cloud_bounds", [list(b) for b in cloud.bounds()])



def test_circle_delta_is_the_motor_reading_per_frame():
    from da6idb.hkl import detector as dt
    g = hv.HklGeometry(image_path=Path("none.h5"), master_path=None,
                       frame_shape=(8, 8), n_frames=3,
                       detector_angles=np.array([[1.0, 2.0, 3.0],
                                                 [10.0, 20.0, 30.0]]))
    assert np.allclose(dt.circle_delta(g), [10.0, 20.0, 30.0])
    # a still detector is recorded once and broadcast over the frames
    g = dataclasses.replace(g, detector_angles=np.array([[1.0], [10.0]]))
    assert np.allclose(dt.circle_delta(g), [10.0, 10.0, 10.0])
    try:
        dt.circle_delta(dataclasses.replace(g, detector_angles=np.zeros((3, 3))))
    except ValueError as error:
        assert "detector circles" in str(error)
    else:
        raise AssertionError("should have refused")


def test_two_theta_matches_the_bragg_condition():
    """Against |Q| from the conversion, which gets there another way."""
    if not have_example():
        return
    from da6idb.hkl import detector as dt
    g = hv.read_geometry(EXAMPLE_IMAGE)
    hxrd = _c.build_converter(g)
    frame = 0
    sample = [float(row[frame]) for row in g.sample_angles]
    nu, delta = (float(row[frame]) for row in g.detector_angles)

    for x, y in ((311.0, 338.0), (120.0, 260.0), (470.0, 430.0)):
        q = hxrd.Ang2Q.area(*sample, nu, delta, UB=np.eye(3))
        magnitude = np.sqrt(sum(c[int(x), int(y)] ** 2 for c in q))
        bragg = 2 * np.degrees(np.arcsin(
            magnitude * hxrd.wavelength / (4 * np.pi)))
        assert np.isclose(dt.two_theta_at(g, x, y, hxrd=hxrd)[frame], bragg,
                          atol=1e-9)
    # the centre pixel is what the circle reads, this scan having nu = 0
    assert np.isclose(dt.two_theta_at(g, *g.center_pixel, hxrd=hxrd)[frame],
                      delta, atol=1e-9)


def test_two_theta_is_exact_at_a_fractional_pixel():
    """The basis is affine, so a centre of mass is not rounded to a pixel."""
    if not have_example():
        return
    from da6idb.hkl import detector as dt
    g = hv.read_geometry(EXAMPLE_IMAGE)
    hxrd = _c.build_converter(g)
    angles = [float(row[0]) for row in g.detector_angles]
    origin, step_x, step_y = dt.detector_basis(hxrd, angles)
    full = np.asarray(hxrd.Ang2Q.getDetectorPos(*angles, dim=2))
    for i, j in ((0, 0), (311, 338), (515, 515), (120, 430)):
        assert np.allclose(origin + i * step_x + j * step_y, full[:, i, j],
                           atol=1e-9)
    # and between pixels it lands between their angles, not on one of them
    low, high = (float(dt.two_theta_at(g, 311.0, y, hxrd=hxrd)[0])
                 for y in (400.0, 401.0))
    middle = float(dt.two_theta_at(g, 311.0, 400.5, hxrd=hxrd)[0])
    assert min(low, high) < middle < max(low, high)
    assert np.isclose(middle, (low + high) / 2, atol=1e-6)


def test_two_theta_follows_both_circles_not_just_delta():
    """The point of asking xrayutilities rather than doing it by hand."""
    if not have_example():
        return
    from da6idb.hkl import detector as dt
    g = hv.read_geometry(EXAMPLE_IMAGE)
    off_centre = (470.0, 430.0)
    swung = dataclasses.replace(
        g, detector_angles=np.array([[3.0] * g.n_frames,
                                     list(g.detector_angles[1])]))
    straight = float(dt.two_theta_at(g, *off_centre)[0])
    turned = float(dt.two_theta_at(swung, *off_centre)[0])
    # 0.031 deg at this pixel: small, but it is the whole difference
    # between the angle the detector read and the angle the spot was at
    assert abs(turned - straight) > 0.02, (straight, turned)
    # a pixel off-centre horizontally is at a larger angle than its vertical
    # offset alone would say -- which is what delta on its own would miss
    vertical_only = float(dt.two_theta_at(g, *g.center_pixel, hxrd=None)[0])
    assert float(dt.two_theta_at(g, 470.0, g.center_pixel[1])[0]) > vertical_only


def _master_with_angles(path, points=5, delta=36.1):
    """A master carrying the full set of diffractometer angles."""
    import numpy as np
    from helpers import write_master
    angles = {
        "psic_mu": np.zeros(points),
        "psic_eta": np.linspace(17.0, 18.0, points),
        "psic_chi": np.full(points, 90.0),
        "psic_phi": np.zeros(points),
        "psic_nu": np.zeros(points),
        "psic_delta": np.full(points, delta),
    }
    write_master(path, points=points, extra_primary=angles)
    return angles


def test_angles_come_from_the_master_when_the_image_has_none():
    """Some image files hold nothing but the stack -- no angles, no clock."""
    from helpers import write_image
    with Sandbox() as d:
        angles = _master_with_angles(d / "s_00007_master.hdf", points=5)
        write_image(d / "pva_s_00007.h5", frames=5, shape=(8, 8),
                    timestamps=False, rois=False)
        g = hv.read_geometry(d / "pva_s_00007.h5")
        assert g.sources["angles"] == "master (by position)"
        assert np.allclose(g.detector_angles[1], angles["psic_delta"])
        assert np.allclose(g.sample_angles[1], angles["psic_eta"])
        # one frame per scan point, so the mapping is one to one
        assert g.detector_angles.shape == (2, 5)


def test_angles_by_position_spread_over_a_different_frame_count():
    from helpers import write_image
    with Sandbox() as d:
        angles = _master_with_angles(d / "s_00007_master.hdf", points=5)
        write_image(d / "pva_s_00007.h5", frames=9, shape=(8, 8),
                    timestamps=False, rois=False)
        g = hv.read_geometry(d / "pva_s_00007.h5")
        assert g.sources["angles"] == "master (by position)"
        assert g.sample_angles.shape == (4, 9)
        # first frame on the first point, last on the last, the rest between
        assert np.isclose(g.sample_angles[1][0], angles["psic_eta"][0])
        assert np.isclose(g.sample_angles[1][-1], angles["psic_eta"][-1])
        assert np.all(np.diff(g.sample_angles[1]) >= 0)


def test_a_timed_image_still_matches_the_master_on_the_clock():
    """The fallback must not take over where there is a clock to match on."""
    from helpers import write_image
    with Sandbox() as d:
        _master_with_angles(d / "s_00007_master.hdf", points=5)
        write_image(d / "pva_s_00007.h5", frames=5, shape=(8, 8), rois=False)
        g = hv.read_geometry(d / "pva_s_00007.h5")
        assert g.sources["angles"] == "master"


def test_the_example_still_takes_its_angles_from_the_image():
    if not have_example():
        return
    assert hv.read_geometry(EXAMPLE_IMAGE).sources["angles"] == "image"


def _master_with_baseline_angles(path, points=5, frame_phi=None):
    """A newer master: phi scanned, every other circle only in the baseline."""
    import h5py
    from helpers import write_master
    baseline = {"psic_mu": 0.0, "psic_eta": 17.5, "psic_chi": 90.0,
                "psic_phi": 0.25, "psic_nu": 0.0, "psic_delta": 36.1}
    phi = np.linspace(0.0, 0.5, points)
    write_master(path, points=points, motors=("psic_phi",),
                 extra_primary={"psic_phi": phi}, baseline=baseline)
    if frame_phi is not None:
        with h5py.File(path, "a") as f:
            f.create_dataset("entry/frame_positions/psic_phi", data=frame_phi)
            f.create_dataset("entry/frame_positions/in_scan",
                             data=np.ones(len(frame_phi), dtype=bool))
    return baseline, phi


def test_unscanned_angles_come_from_the_baseline():
    from helpers import write_image
    with Sandbox() as d:
        baseline, phi = _master_with_baseline_angles(d / "s_00007_master.hdf")
        write_image(d / "s_00007.h5", frames=5, shape=(8, 8),
                    timestamps=False, rois=False)
        g = hv.read_geometry(d / "s_00007.h5", d / "s_00007_master.hdf")
        assert g.sources["angles"] == "master (by position)"
        assert np.allclose(g.sample_angles[3], phi)          # scanned, from primary
        assert np.allclose(g.sample_angles[1], baseline["psic_eta"])
        assert np.allclose(g.detector_angles[1], baseline["psic_delta"])


def test_a_fly_scan_takes_the_scanned_angle_from_its_frame_positions():
    from helpers import write_image
    with Sandbox() as d:
        frame_phi = np.linspace(-0.1, 0.6, 7)                # more frames than points
        baseline, _ = _master_with_baseline_angles(
            d / "s_00007_master.hdf", frame_phi=frame_phi)
        write_image(d / "s_00007.h5", frames=7, shape=(8, 8),
                    timestamps=False, rois=False)
        g = hv.read_geometry(d / "s_00007.h5", d / "s_00007_master.hdf")
        assert g.sources["angles"] == "master (frame positions)"
        assert np.allclose(g.sample_angles[3], frame_phi)
        assert np.allclose(g.sample_angles[2], baseline["psic_chi"])


def test_a_file_not_named_pva_is_transposed_onto_the_same_hkl():
    """The same frames stored the other way round land on the same pixels."""
    if not have_example():
        return
    import shutil

    import h5py
    with Sandbox() as d:
        plain = d / "tise2_2_00152.h5"
        shutil.copy(EXAMPLE_IMAGE, plain)
        with h5py.File(plain, "r+") as f:
            frames = np.asarray(f["entry/data/data"][:3])
            del f["entry/data/data"]
            f.create_dataset("entry/data/data", data=frames.transpose(0, 2, 1))
        ours = hv.read_geometry(EXAMPLE_IMAGE, master=EXAMPLE_MASTER)
        theirs = hv.read_geometry(plain, master=EXAMPLE_MASTER)
        assert theirs.frame_shape == ours.frame_shape
        a = _c.convert(ours, last=2, threshold=1.0)
        b = _c.convert(theirs, last=2, threshold=1.0)
        assert np.array_equal(a.points, b.points)
        assert np.array_equal(a.intensity, b.intensity)
