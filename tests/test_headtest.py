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


def test_pick_target_prefers_overlap_then_size():
    small = Detection(np.array([0, 0, 50, 50], np.float32), 0.9)
    big = Detection(np.array([500, 500, 700, 700], np.float32), 0.9)
    assert pick_target([small, big], None) is big
    assert pick_target([small, big], np.array([2, 2, 52, 52], np.float32)) is small
    assert pick_target([], None) is None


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
