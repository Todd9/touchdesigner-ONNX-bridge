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
