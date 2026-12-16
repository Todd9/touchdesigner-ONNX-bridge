"""Tests for the head test's geometry, decoding and statistics (no model files needed)."""
import math

import numpy as np
import pytest

from onnx_bridge.headtest.detectors import (Detection, YoloHead, iou, letterbox, matrix_to_angles, nms,
                                            roi_from_face_box)
from onnx_bridge.headtest.series import DetectorSeries, crop_roi, pick_target
from onnx_bridge.headtest.stats import Calibration, focal_px, robust_noise, spike_count


def test_letterbox_maps_back():
    img = np.zeros((1080, 1920, 3), np.uint8)
    canvas, scale, (px, py) = letterbox(img, 640)
    assert canvas.shape == (640, 640, 3)
    assert scale == pytest.approx(640 / 1920)
    assert (px, py) == (0, (640 - 360) // 2)
    # a point in model space maps back to the frame
    assert (320 - px) / scale == pytest.approx(960)


def test_iou_and_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    assert iou(boxes[0], boxes[:1])[0] == pytest.approx(1.0)
    assert iou(boxes[0], boxes[2:])[0] == 0
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert keep == [0, 2]


class _FakeSession:
    """Returns one YOLO box at the centre of the model input."""

    def __init__(self, size, w, h):
        self.size, self.w, self.h = size, w, h

    def run(self, _names, _feeds):
        out = np.zeros((1, 5, 3), np.float32)
        out[0, :, 0] = [self.size / 2, self.size / 2, self.w, self.h, 0.9]
        return [out]


@pytest.mark.parametrize("roi", [None, (800, 300, 1120, 620)])
def test_yolo_decode_full_frame_and_crop(roi):
    det = YoloHead.__new__(YoloHead)
    det.input_name, det.size, det.conf = "images", 640, 0.35
    det.session = _FakeSession(640, 64, 64)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    (d,) = det.detect(frame, roi)
    if roi is None:
        # 1920 wide -> scale 1/3: a 64 px box is 192 px, centred in the frame
        assert d.center == pytest.approx((960, 540))
        assert d.w == pytest.approx(192)
    else:
        # 320 px crop -> scale 2: a 64 px box is 32 px, centred in the crop
        assert d.center == pytest.approx((960, 460))
        assert d.w == pytest.approx(32)


def test_crop_roi_is_square_and_has_minimum():
    roi = crop_roi(np.array([900, 500, 960, 580]), 1920, 1080, 3.0, 320)
    assert roi[2] - roi[0] == pytest.approx(320)
    assert roi[3] - roi[1] == pytest.approx(320)
    roi = crop_roi(np.array([800, 400, 1000, 640]), 1920, 1080, 3.0, 320)
    assert roi[2] - roi[0] == pytest.approx(720)


def test_pick_target_follows_track_but_switches_to_a_clearly_bigger_head():
    small = Detection(np.array([0, 0, 50, 50], np.float32), 0.9)
    big = Detection(np.array([500, 500, 700, 700], np.float32), 0.9)
    similar = Detection(np.array([300, 0, 355, 55], np.float32), 0.9)
    assert pick_target([small, big], None) is big
    # stuck on a small false detection: the real (bigger) head wins it back
    assert pick_target([small, big], np.array([2, 2, 52, 52], np.float32)) is big
    # two similar heads: keep the one being tracked
    assert pick_target([small, similar], np.array([2, 2, 52, 52], np.float32)) is small
    assert pick_target([], None) is None


def test_pick_target_anchored_to_a_face_ignores_the_bigger_chair():
    chair = Detection(np.array([0, 300, 300, 600], np.float32), 0.6)
    head = Detection(np.array([400, 100, 560, 300], np.float32), 0.9)
    face = np.array([430, 150, 530, 280], np.float32)
    assert pick_target([chair, head], None, None, face) is head
    assert pick_target([chair], None, None, face) is None  # no head around the face: no answer
    # no face visible: keep tracking the head, don't jump to the bigger chair
    assert pick_target([chair, head], head.box, None) is head


def test_dependency_order_runs_sources_first():
    from types import SimpleNamespace as NS
    from onnx_bridge.headtest.app import _dependency_order
    a = NS(name="yolo_n", anchor="scrfd_crop")
    b = NS(name="scrfd_crop")
    c = NS(name="fused", sources=["scrfd_crop", "yolo_n"])
    assert [s.name for s in _dependency_order([a, c, b])] == ["scrfd_crop", "yolo_n", "fused"]


def test_fused_series_geometric_mean_of_valid_sources():
    from onnx_bridge.headtest.series import FusedSeries, Measurement
    f = FusedSeries("fused", ["a", "b", "c"])
    res = {"a": Measurement(valid=True, x=10, y=20, z=1.0), "b": Measurement(valid=True, x=30, y=40, z=4.0),
           "c": Measurement(valid=False)}
    m = f.update(None, res)
    assert m.valid and m.metrics["n"] == 2
    assert 1 / m.size == pytest.approx(2.0)  # sqrt(1 * 4)
    assert (m.x, m.y) == (20, 30)
    assert not f.update(None, {"c": Measurement()}).valid


def test_detector_series_metrics_with_keypoints():
    class FakeScrfd:
        def detect(self, frame, roi=None):
            kps = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], np.float32)
            return [Detection(np.array([80, 70, 160, 170], np.float32), 0.9, kps=kps)]

    from onnx_bridge.headtest import detectors
    s = DetectorSeries.__new__(DetectorSeries)
    s.metric_names = ["w", "h", "wh", "iod", "kps"]
    s.name, s.primary, s.kind = "scrfd", "iod", "face"
    s.detector, s.crop, s.crop_mult, s.crop_min = FakeScrfd(), False, 3.0, 320
    s.full_every, s.max_jump, s._frames_since_full, s._roi, s.anchor = 15, 1.8, 0, None, None
    from onnx_bridge.headtest.series import Measurement
    s.last = Measurement()
    m = s.update(np.zeros((480, 640, 3), np.uint8), {})
    assert m.valid
    assert m.metrics["w"] == 80 and m.metrics["h"] == 100
    assert m.size == pytest.approx(40)  # primary = eye distance
    assert detectors  # imported for the type check in DetectorSeries.__init__


def test_roi_from_face_box_matches_3ddfa_rule():
    roi = roi_from_face_box([100, 100, 200, 200])
    assert roi[2] - roi[0] == pytest.approx(158)
    assert (roi[1] + roi[3]) / 2 == pytest.approx(150 + 14)


def test_matrix_to_angles_identity_and_yaw():
    assert matrix_to_angles(np.eye(3)) == pytest.approx((0, 0, 0))
    a = math.radians(30)
    R = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
    yaw, pitch, roll = matrix_to_angles(R)
    assert yaw == pytest.approx(30)
    assert pitch == pytest.approx(0, abs=1e-6) and roll == pytest.approx(0, abs=1e-6)


def test_robust_noise_recovers_white_noise_and_ignores_slow_motion():
    rng = np.random.default_rng(0)
    still = 2.0 + rng.normal(0, 0.01, 2000)
    assert robust_noise(still) == pytest.approx(0.01, rel=0.1)
    walking = np.linspace(1, 3, 2000) + rng.normal(0, 0.01, 2000)
    assert robust_noise(walking) == pytest.approx(0.01, rel=0.1)
    spiky = still.copy()
    spiky[::100] += 0.5
    assert robust_noise(spiky) == pytest.approx(0.01, rel=0.15)
    assert spike_count(spiky, robust_noise(spiky)) >= 20


def test_calibration(tmp_path):
    f = focal_px(1920, 90)
    assert f == pytest.approx(960)
    cal = Calibration(tmp_path / "cal.json")
    cal.ensure_default("a:w", f, 0.16)
    assert cal.distance("a:w", 960 * 0.16 / 2) == pytest.approx(2.0)
    assert cal.calibrate("a:w", [100.0] * 30, 1.5)
    assert cal.distance("a:w", 50) == pytest.approx(3.0)
    cal.save()
    again = Calibration(tmp_path / "cal.json")
    assert again.k["a:w"] == pytest.approx(150) and again.measured["a:w"]
    assert math.isnan(cal.distance("a:w", 0))


def test_own_noise_separates_model_noise_from_shared_motion():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("ah", pathlib.Path(__file__).parents[1] / "tools" / "analyze_headtest.py")
    ah = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ah)
    rng = np.random.default_rng(1)
    motion = rng.normal(0, 0.005, 5000)  # shared by every model
    sig = {"a:w": 0.002, "b:w": 0.004, "c:w": 0.008}
    diffs = {k: motion + rng.normal(0, s, 5000) for k, s in sig.items()}
    related = {k: {k} for k in diffs}
    own = ah.own_noise(diffs, list(diffs), related)
    for k, s in sig.items():
        assert math.sqrt(own[k]) == pytest.approx(s, rel=0.2)


def test_two_point_calibration_removes_box_padding(tmp_path):
    # a box that is K/Z + b pixels wide: one point can't fit it everywhere, two can
    K, b = 300.0, 25.0
    size_at = lambda z: K / z + b  # noqa: E731
    cal = Calibration(tmp_path / "cal.json")
    cal.add_point("s:w", "mid", [size_at(1.5)] * 20, 1.5)
    assert cal.distance("s:w", size_at(1.5)) == pytest.approx(1.5)
    assert cal.distance("s:w", size_at(2.7)) == pytest.approx(2.7, rel=0.1)
    assert abs(cal.distance("s:w", size_at(2.7)) - 2.7) > 0.05  # single point is biased away from its distance
    cal.add_point("s:w", "near", [size_at(0.9)] * 20, 0.9)
    cal.add_point("s:w", "far", [size_at(2.4)] * 20, 2.4)
    for z in (0.76, 1.2, 2.0, 2.74):
        assert cal.distance("s:w", size_at(z)) == pytest.approx(z, rel=1e-6)
    cal.save()
    again = Calibration(tmp_path / "cal.json")
    assert again.b["s:w"] == pytest.approx(b) and again.k["s:w"] == pytest.approx(K)
    assert again.describe("s:w") == "near@0.90,mid@1.50,far@2.40"


def test_wall_coords_tilt_and_height():
    from onnx_bridge.headtest.stats import wall_coords
    # level camera: depth is the distance out from the wall; image centre is lens height
    x, h, out = wall_coords(960, 540, 2.0, 1920, 1080, 1000, 0.0, 2.13)
    assert (x, h, out) == pytest.approx((0, 2.13, 2.0))
    # tilted 15 deg down: a point on the axis at depth 2 is 2*sin15 below the lens, 2*cos15 out
    x, h, out = wall_coords(960, 540, 2.0, 1920, 1080, 1000, 15.0, 2.13)
    assert h == pytest.approx(2.13 - 2 * math.sin(math.radians(15)))
    assert out == pytest.approx(2 * math.cos(math.radians(15)))
    # right of centre in the image -> positive x
    assert wall_coords(1460, 540, 2.0, 1920, 1080, 1000, 15.0, 2.13)[0] == pytest.approx(1.0)


def test_median_series_removes_a_one_frame_spike():
    from onnx_bridge.headtest.series import MedianSeries, Measurement
    med = MedianSeries("fused_med", "fused", 5)
    out = []
    for z in [2.0, 2.0, 2.0, 3.5, 2.0, 2.0]:
        m = med.update(None, {"fused": Measurement(valid=True, x=0, y=0, z=z)})
        out.append(1 / m.size)
    assert max(out) == pytest.approx(2.0)
    assert not med.update(None, {"fused": Measurement()}).valid


def test_bad_two_point_fit_falls_back_to_one_point(tmp_path):
    cal = Calibration(tmp_path / "cal.json")
    cal.add_point("s:w", "near", [300.0] * 20, 0.9)
    cal.add_point("s:w", "far", [298.0] * 20, 2.4)  # didn't actually move
    assert cal.b["s:w"] == 0.0 and "s:w" in cal.warnings
    assert cal.k["s:w"] > 0
