"""HeadOutput: fallback, matte check, median and geometry, with no models."""
import math

import numpy as np
import pytest

from onnx_bridge.head.series import Measurement
from onnx_bridge.head.tracker import SOURCE_FACE, SOURCE_HEAD, Geometry, HeadOutput

GEO = Geometry(width=1920, height=1080, hfov=90.0, tilt=0.0, cam_height=2.0)


def face(z, x=960, y=540):
    return Measurement(valid=True, x=x, y=y, z=z, box=np.array([x - 50, y - 60, x + 50, y + 60], np.float32))


def head(z, x=960, y=500, w=160):
    return Measurement(valid=True, x=x, y=y, z=z, box=np.array([x - w / 2, y - 90, x + w / 2, y + 90], np.float32))


def test_face_result_and_wall_coordinates():
    out = HeadOutput(median=1)
    r = out.step(face(2.0), None, GEO)
    assert r.valid and r.source == SOURCE_FACE
    assert r.z == pytest.approx(2.0)
    assert (r.u, r.v) == pytest.approx((0.5, 0.5))
    assert r.wall_out == pytest.approx(2.0) and r.wall_height == pytest.approx(2.0) and r.wall_x == pytest.approx(0)


def test_yolo_fallback_uses_learned_ratio_and_offset():
    out = HeadOutput(median=1, ratio_min=5)
    for _ in range(10):  # YOLO's calibration reads 10% far, and the head centre sits 40 px above the face
        out.step(face(2.0), head(2.2), GEO)
    r = out.step(None, head(2.2), GEO)
    assert r.valid and r.source == SOURCE_HEAD
    assert r.z == pytest.approx(2.0)
    assert r.y == pytest.approx(540)  # face position restored from the learned offset
    assert math.isnan(r.yaw)


def test_no_fallback_before_ratio_is_learned_or_when_disabled():
    out = HeadOutput(median=1, ratio_min=5)
    out.step(face(2.0), head(2.2), GEO)
    assert not out.step(None, head(2.2), GEO).valid
    off = HeadOutput(median=1, fallback=False, ratio_min=1)
    off.step(face(2.0), head(2.2), GEO)
    assert not off.step(None, head(2.2), GEO).valid


def test_median_removes_spike_and_gap_restarts_window():
    out = HeadOutput(median=5)
    zs = [out.step(face(z), None, GEO).z for z in (2.0, 2.0, 2.0, 3.0, 2.0)]
    assert max(z for z in zs if math.isfinite(z)) == pytest.approx(2.0)
    assert math.isnan(zs[0])  # first frames wait for a majority
    assert not out.step(None, None, GEO).valid
    # after a gap: nothing until the window has a majority (3 of 5), and nothing stale
    assert not out.step(face(9.0), None, GEO).valid  # a lone false detection never gets out
    assert not out.step(face(1.0), None, GEO).valid
    assert out.step(face(1.0), None, GEO).z == pytest.approx(1.0)


def test_matte_check_rejects_detections_off_the_person():
    alpha = np.zeros((1080, 1920), np.uint8)
    out = HeadOutput(median=1, matte_check=True)
    assert not out.step(face(2.0), None, GEO, alpha=alpha).valid
    alpha[500:600, 900:1000] = 255
    assert out.step(face(2.0), None, GEO, alpha=alpha).valid
    assert HeadOutput(median=1).step(face(2.0), None, GEO, alpha=np.zeros((1080, 1920), np.uint8)).valid


def test_mounted_calibration_solves_angles_refits_depths_and_verifies(tmp_path):
    from onnx_bridge.head.geometry import focal_px, rotation_from_angles
    from onnx_bridge.head.series import FusedSeries
    from onnx_bridge.head.tracker import HeadTracker

    W, H, cam_h, eye_h = 1920, 1080, 2.13, 1.65
    geo = Geometry(width=W, height=H, hfov=78.0, tilt=0.0, cam_height=cam_h)
    t = HeadTracker(None, tmp_path / "cal.json", series=[FusedSeries("fused", [])], geometry=geo)
    t.eye_height = eye_h
    true = rotation_from_angles(14.0, -2.0, 0.5)
    f = focal_px(W, 78.0)

    def stand(d):
        p = true.T @ np.array([0.0, eye_h - cam_h, d])  # eyes in camera coordinates
        u, v = W / 2 + f * p[0] / p[2], H / 2 + f * p[1] / p[2]
        t._eyes.clear(); t._recent.clear()
        for _ in range(30):
            t._eyes.append((u, v)); t._recent.append((u, v, p[2]))
        return p[2]

    # one model's size, K/z + b with z the true depth along the tilted axis
    t.calib.ensure_default("m:w", f, 0.16)
    for label, d in (("near", 0.9), ("far", 2.4)):
        z = stand(d)
        t.calib.add_point("m:w", label, [400.0 / z + 20.0] * 20, d)  # what calibrate() would record
        t.calibrate(label, d)
    m = t.mounting
    assert (m.tilt, m.yaw, m.roll) == pytest.approx((14.0, -2.0, 0.5), abs=1e-6)
    assert t.calib.k["m:w"] == pytest.approx(400.0) and t.calib.b["m:w"] == pytest.approx(20.0)
    assert "measured tilt 14.0" in t.describe_calibration() and "mounted" in t.describe_calibration()

    # verify at 1.5 m, with the measured angles in use: reads the tape distance and eye height
    t.geo.tilt, t.geo.yaw, t.geo.roll = m.tilt, m.yaw, m.roll
    stand(1.5)
    msg = t.verify(1.5)
    assert "reads 1.50 m (+0 cm" in msg and "eye height 1.65 m (+0 cm)" in msg
    # without the angles applied (camera assumed level), the check shows the error
    t.geo.tilt = t.geo.yaw = t.geo.roll = 0.0
    assert "reads 1.50" not in t.verify(1.5)

    # the solve survives a reload
    t2 = HeadTracker(None, tmp_path / "cal.json", series=[FusedSeries("fused", [])], geometry=Geometry())
    assert t2.calib.k["m:w"] == pytest.approx(400.0)
    t2.geo.cam_height = cam_h
    t2.set_eye_height(eye_h)
    assert t2.mounting.tilt == pytest.approx(14.0, abs=1e-6)


def test_level_calibration_without_eye_height_uses_floor_distances(tmp_path):
    from onnx_bridge.head.series import FusedSeries
    from onnx_bridge.head.tracker import HeadTracker
    t = HeadTracker(None, tmp_path / "cal.json", series=[FusedSeries("fused", [])], geometry=Geometry())
    t.calib.ensure_default("m:w", 1000, 0.16)
    for label, d in (("near", 0.9), ("far", 2.4)):
        t._eyes.append((960, 540))
        t.calib.add_point("m:w", label, [300.0 / d + 10] * 20, d)
        t.calibrate(label, d)
    assert t.mounting is None
    assert t.calib.k["m:w"] == pytest.approx(300.0) and t.calib.b["m:w"] == pytest.approx(10.0)
    assert "level" in t.describe_calibration()
