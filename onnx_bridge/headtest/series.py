"""A "series" is one way of measuring the head: a model, how it's fed (full
frame or a crop around the last result), and which size it reports.

Each series turns a frame into a Measurement whose ``size`` (pixels) shrinks
as the person moves away, so distance = K / size, with K from calibration.
Every series also logs its other size metrics, so the analyzer can compare,
say, SCRFD box width against SCRFD eye distance from the same run.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .detectors import Detection, Scrfd, Tddfa, YoloHead, iou, roi_from_face_box

# Rough real-world sizes (metres) behind each metric, only used until you
# calibrate with the C key; after that, K is measured.
REAL_SIZE = {
    "w": 0.16,      # head box width (YOLO) / face box width (SCRFD)
    "h": 0.22,      # head box height / face box height
    "wh": 0.19,     # sqrt(w * h)
    "iod": 0.063,   # distance between the eye keypoints
    "kps": 0.045,   # RMS distance of the 5 face keypoints from their centroid
    "scale": 0.15,  # 3DDFA scale, expressed as the pixel width of 15 cm of face
}
BFM_UNITS_PER_15CM = 150000.0  # 3DDFA's BFM mesh is in micrometres


@dataclass
class Measurement:
    valid: bool = False
    x: float = math.nan  # centre, frame pixels
    y: float = math.nan
    size: float = math.nan  # primary size metric, pixels
    score: float = math.nan
    ms: float = 0.0
    box: Optional[np.ndarray] = None
    roi: Optional[np.ndarray] = None  # region the model looked at (crop modes)
    kps: Optional[np.ndarray] = None
    metrics: Dict[str, float] = field(default_factory=dict)


class Series:
    name: str = ""
    kind: str = ""
    metric_names: List[str] = []
    primary: str = ""

    def __init__(self, name: str, primary: str):
        self.name = name
        if primary not in self.metric_names:
            raise ValueError(f"{name}: metric {primary!r} not in {self.metric_names}")
        self.primary = primary
        self.last: Measurement = Measurement()

    def reset(self) -> None:
        self.last = Measurement()

    def update(self, frame: np.ndarray, results: Dict[str, Measurement]) -> Measurement:
        t0 = time.perf_counter()
        m = self._measure(frame, results)
        m.ms = (time.perf_counter() - t0) * 1000
        if m.valid:
            m.size = m.metrics.get(self.primary, math.nan)
        self.last = m
        return m

    def _measure(self, frame, results) -> Measurement:
        raise NotImplementedError


def crop_roi(box: np.ndarray, frame_w: int, frame_h: int, mult: float, min_side: float) -> np.ndarray:
    """Square region centred on ``box``, ``mult`` times its larger side."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(mult * max(box[2] - box[0], box[3] - box[1]), min_side)
    side = min(side, max(frame_w, frame_h))
    return np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], np.float32)


def pick_target(dets: List[Detection], prev: Optional[np.ndarray]) -> Optional[Detection]:
    """The viewer: the detection overlapping last frame's box, else the largest."""
    if not dets:
        return None
    if prev is not None:
        overlaps = iou(prev, np.stack([d.box for d in dets]))
        best = int(np.argmax(overlaps))
        if overlaps[best] > 0.3:
            return dets[best]
    return max(dets, key=lambda d: d.w * d.h)


class DetectorSeries(Series):
    """YOLO head or SCRFD face boxes, full frame or cropped around the last box."""

    def __init__(self, name: str, detector, crop: bool = False, primary: str = "w",
                 crop_mult: float = 3.0, crop_min: float = 320.0):
        self.kind = "head" if isinstance(detector, YoloHead) else "face"
        self.metric_names = ["w", "h", "wh"] + (["iod", "kps"] if isinstance(detector, Scrfd) else [])
        super().__init__(name, primary)
        self.detector = detector
        self.crop = crop
        self.crop_mult = crop_mult
        self.crop_min = crop_min

    def _measure(self, frame, results) -> Measurement:
        fh, fw = frame.shape[:2]
        prev = self.last.box if self.last.valid else None
        roi = None
        dets: List[Detection] = []
        if self.crop and prev is not None:
            roi = crop_roi(prev, fw, fh, self.crop_mult, self.crop_min)
            dets = self.detector.detect(frame, roi)
        if not dets:
            roi = None
            dets = self.detector.detect(frame)
        d = pick_target(dets, prev)
        if d is None:
            return Measurement()
        m = Measurement(valid=True, x=d.center[0], y=d.center[1], score=d.score, box=d.box, roi=roi, kps=d.kps)
        m.metrics = {"w": d.w, "h": d.h, "wh": math.sqrt(max(d.w * d.h, 0.0))}
        if d.kps is not None:
            m.metrics["iod"] = float(np.linalg.norm(d.kps[1] - d.kps[0]))
            m.metrics["kps"] = float(np.sqrt(((d.kps - d.kps.mean(0)) ** 2).sum(1).mean()))
        return m


class TddfaSeries(Series):
    """3DDFA_V2 scale/pose.

    mode "box":   crop from the face series' box every frame (3DDFA's own demo).
    mode "track": crop from this series' own previous fit, re-seeded from the
                  face box when it loses the face or drifts away from it, so
                  face-box jitter doesn't feed into the crop.
    """

    kind = "3d"
    metric_names = ["scale", "yaw", "pitch", "roll"]

    def __init__(self, name: str, tddfa: Tddfa, source: str, mode: str = "box", primary: str = "scale"):
        super().__init__(name, primary)
        self.tddfa = tddfa
        self.source = source
        self.mode = mode
        self._rel: Optional[np.ndarray] = None  # roi relative to the fit: (dx, dy, side) / scale

    def reset(self) -> None:
        super().reset()
        self._rel = None

    def _measure(self, frame, results) -> Measurement:
        src = results.get(self.source)
        box_roi = roi_from_face_box(src.box) if src is not None and src.valid else None
        roi = box_roi
        if self.mode == "track" and self.last.valid and self._rel is not None:
            s = self.last.metrics["scale"]
            cx, cy = self.last.x + self._rel[0] * s, self.last.y + self._rel[1] * s
            half = self._rel[2] * s / 2
            roi = np.array([cx - half, cy - half, cx + half, cy + half], np.float32)
            if box_roi is not None and iou(roi, box_roi[None])[0] < 0.5:
                roi = box_roi  # drifted: re-seed from the face box
        if roi is None:
            return Measurement()
        r = self.tddfa.fit(frame, roi)
        scale = r.scale_px * BFM_UNITS_PER_15CM
        if not (scale > 1):
            return Measurement()
        if self.mode == "track" and roi is box_roi:
            rc = ((roi[0] + roi[2]) / 2, (roi[1] + roi[3]) / 2)
            self._rel = np.array([(rc[0] - r.center[0]) / scale, (rc[1] - r.center[1]) / scale,
                                  (roi[2] - roi[0]) / scale], np.float32)
        m = Measurement(valid=True, x=r.center[0], y=r.center[1], score=src.score if src and src.valid else math.nan,
                        roi=roi)
        m.metrics = {"scale": scale, "yaw": r.yaw, "pitch": r.pitch, "roll": r.roll}
        return m
