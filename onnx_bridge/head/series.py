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
    "inv": None,    # fused: size is already 1 / distance, so K starts at 1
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
    z: float = math.nan  # distance in metres, filled in by the app after calibration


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


def _area(box: np.ndarray) -> float:
    return max(float((box[2] - box[0]) * (box[3] - box[1])), 1e-6)


def crop_roi(box: np.ndarray, frame_w: int, frame_h: int, mult: float, min_side: float) -> np.ndarray:
    """Square region centred on ``box``, ``mult`` times its larger side."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(mult * max(box[2] - box[0], box[3] - box[1]), min_side)
    side = min(side, max(frame_w, frame_h))
    return np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], np.float32)


def _roi_still_fits(roi: np.ndarray, box: np.ndarray, mult: float, min_side: float) -> bool:
    """Keep using ``roi`` while the box stays in its middle and roughly the planned size."""
    side = roi[2] - roi[0]
    want = max(mult * max(box[2] - box[0], box[3] - box[1]), min_side)
    if not (0.75 < want / side < 1.33):
        return False
    margin = side * 0.15
    return (box[0] > roi[0] + margin and box[2] < roi[2] - margin and
            box[1] > roi[1] + margin and box[3] < roi[3] - margin)


def pick_target(dets: List[Detection], prev: Optional[np.ndarray], switch_ratio: Optional[float] = 1.5,
                face: Optional[np.ndarray] = None) -> Optional[Detection]:
    """Choose the viewer's head among this frame's detections.

    face given (a face detector's box this frame): the tightest box that
      contains the face's centre, or None. A chair back or a shelf can look
      like a head to YOLO, but it never has a face in it.
    otherwise: keep following last frame's box. With ``switch_ratio``, switch
      to any detection that much bigger; without it, only re-pick (the
      largest) when the track is lost.
    """
    if not dets:
        return None
    if face is not None:
        fx, fy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
        holders = [d for d in dets if d.box[0] <= fx <= d.box[2] and d.box[1] <= fy <= d.box[3]]
        return min(holders, key=lambda d: d.w * d.h) if holders else None
    largest = max(dets, key=lambda d: d.w * d.h)
    if prev is not None:
        overlaps = iou(prev, np.stack([d.box for d in dets]))
        best = int(np.argmax(overlaps))
        if overlaps[best] > 0.3:
            tracked = dets[best]
            if switch_ratio is None or largest.w * largest.h < switch_ratio * tracked.w * tracked.h:
                return tracked
    return largest


def _contains(box: np.ndarray, other: np.ndarray) -> bool:
    cx, cy = (other[0] + other[2]) / 2, (other[1] + other[3]) / 2
    return bool(box[0] <= cx <= box[2] and box[1] <= cy <= box[3])


class DetectorSeries(Series):
    """YOLO head or SCRFD face boxes, full frame or cropped around the last box."""

    def __init__(self, name: str, detector, crop: bool = False, primary: str = "w",
                 crop_mult: float = 3.0, crop_min: float = 320.0, full_every: int = 15,
                 anchor: Optional[str] = None):
        self.kind = "head" if isinstance(detector, YoloHead) else "face"
        self.metric_names = ["w", "h", "wh"] + (["iod", "kps"] if isinstance(detector, Scrfd) else [])
        super().__init__(name, primary)
        self.detector = detector
        self.crop = crop
        self.crop_mult = crop_mult
        self.crop_min = crop_min
        # Crop mode still checks the whole frame now and then, so a bigger
        # (closer) head that walks in is noticed.
        self.full_every = full_every
        self.max_jump = 1.8  # area ratio per frame that counts as a glitch
        self._frames_since_full = 0
        self._roi: Optional[np.ndarray] = None
        # Name of a face series whose box picks which head box is the viewer
        # (see pick_target). Must run before this series.
        self.anchor = anchor

    def _stable_roi(self, box: np.ndarray, fw: int, fh: int) -> np.ndarray:
        """The crop stays put until the head nears its edge or changes size a
        lot. A crop that follows the box every frame closes a feedback loop
        (box -> crop -> box) that made YOLO flip between two box sizes on
        alternate frames."""
        new = crop_roi(box, fw, fh, self.crop_mult, self.crop_min)
        if self._roi is not None:
            # compare against the unclipped plan; clipping at the frame edge is fine
            if _roi_still_fits(self._roi, box, self.crop_mult, self.crop_min) or \
                    (new[2] - new[0] >= max(fw, fh) and self._roi[2] - self._roi[0] >= max(fw, fh)):
                return self._roi
        self._roi = new
        return new

    def reset(self) -> None:
        super().reset()
        self._roi = None

    def planned_roi(self, frame: np.ndarray):
        """The region this series will most likely run on this frame (None =
        whole frame), so a batching detector can run several series' regions
        in one call beforehand (Scrfd.prefetch). Only a hint: _measure still
        decides, and anything not prefetched simply runs on its own."""
        prev = self.last.box if self.last.valid else None
        if not self.crop or prev is None:
            return None
        return self._stable_roi(prev, frame.shape[1], frame.shape[0])

    def _measure(self, frame, results) -> Measurement:
        fh, fw = frame.shape[:2]
        prev = self.last.box if self.last.valid else None
        face = None
        if self.anchor and self.anchor in results and results[self.anchor].valid:
            face = results[self.anchor].box
        # anchored: never switch on size alone (the chair problem); a visible face decides
        switch = None if self.anchor else 1.5
        if face is not None and prev is not None and not _contains(prev, face):
            prev = None  # tracking the wrong thing: search the whole frame for the face's head
            self._roi = None
        roi = None
        dets: List[Detection] = []
        self._frames_since_full += 1
        if self.crop and prev is not None and self._frames_since_full >= self.full_every:
            # Periodic look at the whole frame, only to notice a bigger (closer)
            # head. The measurement itself still comes from the crop, so the
            # two input scales never alternate in the output.
            self._frames_since_full = 0
            other = pick_target(self.detector.detect(frame), prev, switch, face)
            if other is not None and iou(prev, other.box[None])[0] < 0.3:
                prev = other.box
        if self.crop and prev is not None:
            roi = self._stable_roi(prev, fw, fh)
            dets = self.detector.detect(frame, roi)
            d = pick_target(dets, prev, switch, face)
            # A crop only sees what's near the last box: if the size jumps,
            # distrust it and look at the whole frame instead.
            if d is None or not (1 / self.max_jump < (d.w * d.h) / _area(prev) < self.max_jump):
                dets = []
        if not dets:
            roi = None
            self._roi = None
            self._frames_since_full = 0
            dets = self.detector.detect(frame)
        d = pick_target(dets, prev, switch, face)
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

    # 3DDFA always returns a fit, face or no face. Without a face from the
    # source series for this many frames, stop (and drop the tracked crop).
    MAX_FRAMES_WITHOUT_FACE = 2

    def reset(self) -> None:
        super().reset()
        self._rel = None
        self._no_face = 0

    def _measure(self, frame, results) -> Measurement:
        src = results.get(self.source)
        if src is not None and src.valid:
            self._no_face = 0
        else:
            self._no_face = getattr(self, "_no_face", 0) + 1
            if self._no_face > self.MAX_FRAMES_WITHOUT_FACE:
                self.last = Measurement()
                self._rel = None
                return Measurement()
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


class FusedSeries(Series):
    """Average of other series' calibrated distances (geometric mean).

    The models' frame-to-frame noise turned out to be mostly independent, so
    averaging n of them should cut it by up to sqrt(n). Uses whichever sources
    are valid this frame. ``size`` is 1 / distance so the usual K / size
    calibration still applies (K = 1 until you press C).
    """

    kind = "fused"
    metric_names = ["inv", "n"]

    def __init__(self, name: str, sources: List[str]):
        super().__init__(name, "inv")
        self.sources = sources

    def _measure(self, frame, results) -> Measurement:
        ms = [results[s] for s in self.sources if s in results and results[s].valid and results[s].z > 0]
        if not ms:
            return Measurement()
        z = math.exp(sum(math.log(m.z) for m in ms) / len(ms))
        m = Measurement(valid=True, x=float(np.mean([m.x for m in ms])), y=float(np.mean([m.y for m in ms])),
                        score=float(len(ms)))
        m.metrics = {"inv": 1.0 / z, "n": float(len(ms))}
        return m


class MedianSeries(Series):
    """Running median of another series' distance over the last ``n`` frames.

    Removes single-frame spikes without smoothing out real motion (it adds
    (n - 1) / 2 frames of delay: 2 frames, 67 ms, for n = 5 at 30 fps). Any
    heavier filtering is left to TouchDesigner.
    """

    kind = "median"
    metric_names = ["inv"]

    def __init__(self, name: str, source: str, n: int = 5):
        super().__init__(name, "inv")
        self.source = source
        self.sources = [source]  # for dependency ordering / calibration status
        self.n = n
        self._z: List[float] = []
        self._xy: List[tuple] = []

    def reset(self) -> None:
        super().reset()
        self._z, self._xy = [], []

    def _measure(self, frame, results) -> Measurement:
        src = results.get(self.source)
        if src is None or not src.valid or not src.z > 0:
            self._z, self._xy = [], []  # a gap restarts the window: no stale values
            return Measurement()
        self._z = (self._z + [src.z])[-self.n:]
        self._xy = (self._xy + [(src.x, src.y)])[-self.n:]
        z = float(np.median(self._z))
        x, y = (float(np.median([p[0] for p in self._xy])), float(np.median([p[1] for p in self._xy])))
        m = Measurement(valid=True, x=x, y=y, score=src.score)
        m.metrics = {"inv": 1.0 / z}
        return m


def dependency_order(series: List[Series]) -> List[Series]:
    """Run each series after the ones it reads from (anchor face, 3DDFA source, fused sources)."""
    names = {s.name for s in series}

    def deps(s):
        d = [getattr(s, "anchor", None), getattr(s, "source", None)] + list(getattr(s, "sources", []))
        return {x for x in d if x and x in names}

    done, out, pending = set(), [], list(series)
    while pending:
        ready = [s for s in pending if deps(s) <= done] or pending[:1]  # (cycle: just go)
        for s in ready:
            out.append(s)
            done.add(s.name)
            pending.remove(s)
    return out
