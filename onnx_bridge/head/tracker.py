"""Production head tracker: one result per frame for a head-coupled camera.

Pipeline, chosen from the headtest runs (see CLAUDE.md "live results"):

    SCRFD (full frame) --+
    SCRFD (crop) --------+--> geometric mean of distances ("fused")
    3DDFA_V2 scale ------+         |
                                   v
    YOLO head box (anchored to the face) --> fallback while no face is visible,
                                   |         scaled by the fused/YOLO ratio and
                                   |         face/head offset learned while
                                   |         both were visible
                                   v
                          optional matte check (last RVM matte)
                                   v
                          running median over N frames (spikes only; any
                          heavier filtering is done in TouchDesigner)
                                   v
                   z (depth along the camera axis) + wall coordinates

``HeadOutput`` is the last three stages on their own, so they can be tested
without models. ``HeadTracker`` owns the models, series and calibration.
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .series import (REAL_SIZE, DetectorSeries, FusedSeries, Measurement, Series, TddfaSeries,
                     dependency_order)
from .stats import Calibration, focal_px, wall_coords

log = logging.getLogger(__name__)

SOURCE_NONE, SOURCE_FACE, SOURCE_HEAD = 0, 1, 2
SOURCE_NAMES = {SOURCE_NONE: "", SOURCE_FACE: "face", SOURCE_HEAD: "head"}


@dataclass
class HeadResult:
    valid: bool = False
    source: int = SOURCE_NONE  # 1 = face models, 2 = YOLO head fallback
    z: float = math.nan  # metres, depth along the camera axis (after the median)
    z_raw: float = math.nan  # same, before the median
    x: float = math.nan  # pixels (head/face centre)
    y: float = math.nan
    u: float = math.nan  # 0..1, left to right
    v: float = math.nan  # 0..1, bottom to top (TouchDesigner convention)
    wall_x: float = math.nan  # metres to the camera's right
    wall_height: float = math.nan  # metres above the floor
    wall_out: float = math.nan  # metres out from the wall, horizontally
    yaw: float = math.nan  # degrees, from 3DDFA when the face is visible
    pitch: float = math.nan
    roll: float = math.nan
    models: int = 0  # how many face models contributed this frame
    ms: float = 0.0
    box: Optional[np.ndarray] = None  # for the preview: face or head box, pixels


@dataclass
class Geometry:
    width: int = 1920
    height: int = 1080
    hfov: float = 78.0
    tilt: float = 15.0
    cam_height: float = 2.13

    @property
    def focal(self) -> float:
        return focal_px(self.width, self.hfov)


class HeadOutput:
    """Fallback, matte check, median and geometry (no models involved)."""

    def __init__(self, median: int = 5, fallback: bool = True, matte_check: bool = False,
                 ratio_window: int = 90, ratio_min: int = 10):
        self.median = max(1, int(median))
        self.fallback = fallback
        self.matte_check = matte_check
        self.ratio_min = ratio_min
        self._ratio: deque = deque(maxlen=ratio_window)  # fused z / head z
        self._offset: deque = deque(maxlen=ratio_window)  # (face - head centre) / head width
        self._win: deque = deque(maxlen=self.median)

    def set_median(self, n: int) -> None:
        self.median = max(1, int(n))
        self._win = deque(list(self._win)[-self.median:], maxlen=self.median)

    def reset(self) -> None:
        self._ratio.clear()
        self._offset.clear()
        self._win.clear()

    @property
    def fallback_ready(self) -> bool:
        return len(self._ratio) >= self.ratio_min

    @staticmethod
    def _on_person(alpha: Optional[np.ndarray], x: float, y: float) -> bool:
        if alpha is None:
            return True
        h, w = alpha.shape[:2]
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            return False
        return alpha[yi, xi] >= 128

    def step(self, face: Optional[Measurement], head: Optional[Measurement], geo: Geometry,
             pose: Optional[Dict[str, float]] = None, alpha: Optional[np.ndarray] = None,
             models: int = 0, face_box: Optional[np.ndarray] = None) -> HeadResult:
        check = alpha if self.matte_check else None
        face_ok = face is not None and face.valid and face.z > 0 and self._on_person(check, face.x, face.y)
        head_ok = (head is not None and head.valid and head.z > 0 and head.box is not None
                   and self._on_person(check, head.x, head.y))
        head_w = float(head.box[2] - head.box[0]) if head_ok else 0.0

        if face_ok and head_ok and head_w > 0:
            self._ratio.append(face.z / head.z)
            self._offset.append(((face.x - head.x) / head_w, (face.y - head.y) / head_w))

        if face_ok:
            z, x, y, src, box = face.z, face.x, face.y, SOURCE_FACE, face_box
        elif head_ok and self.fallback and self.fallback_ready and head_w > 0:
            r = float(np.median(self._ratio))
            ox, oy = np.median(np.array(self._offset), axis=0)
            z, x, y, src, box = head.z * r, head.x + ox * head_w, head.y + oy * head_w, SOURCE_HEAD, head.box
            pose = None  # no face, no pose
        else:
            self._win.clear()  # a gap restarts the median: no stale values afterwards
            return HeadResult()

        self._win.append((z, x, y))
        if len(self._win) < (self.median + 1) // 2:
            # Just (re)acquired: wait until the median has a majority, so a lone
            # false detection after a gap never gets out (2 frames for median 5).
            return HeadResult()
        zm, xm, ym = (float(v) for v in np.median(np.array(self._win), axis=0))
        wx, wh, wo = wall_coords(xm, ym, zm, geo.width, geo.height, geo.focal, geo.tilt, geo.cam_height)
        pose = pose or {}
        return HeadResult(valid=True, source=src, z=zm, z_raw=z, x=xm, y=ym, u=xm / geo.width,
                          v=1.0 - ym / geo.height, wall_x=wx, wall_height=wh, wall_out=wo,
                          yaw=pose.get("yaw", math.nan), pitch=pose.get("pitch", math.nan),
                          roll=pose.get("roll", math.nan), models=models if src == SOURCE_FACE else 0,
                          box=box)


class HeadTracker:
    """Models + series + calibration -> HeadResult per frame.

    Not thread-safe: the bridge calls it from one thread only (the head
    thread), including the calibration and settings methods.
    """

    SIZE_HISTORY = 60  # frames of sizes kept for calibration and alignment
    YOLO_EVERY = 3  # while a face is visible, run YOLO on every Nth frame

    def __init__(self, model_dir: Path, calib_path: Optional[Path], fuse: Sequence[str] = ("scrfd", "scrfd_crop", "tddfa"),
                 yolo_fallback: bool = True, median: int = 5, matte_check: bool = False,
                 providers: Sequence[str] = ("CUDAExecutionProvider", "CPUExecutionProvider"),
                 geometry: Optional[Geometry] = None, series: Optional[List[Series]] = None):
        self.geo = geometry or Geometry()
        self.calib = Calibration(calib_path)
        self.notes: List[str] = []  # problems worth telling TouchDesigner about
        self.out = HeadOutput(median, yolo_fallback, matte_check)
        self.series = series if series is not None else self._build(model_dir, list(fuse), yolo_fallback, providers)
        self.order = dependency_order(self.series)
        self.byname = {s.name: s for s in self.series}
        self.fused: Optional[FusedSeries] = next((s for s in self.series if isinstance(s, FusedSeries)), None)
        self.yolo: Optional[Series] = self.byname.get("yolo_n")
        self.tddfa: Optional[Series] = next((s for s in self.series if isinstance(s, TddfaSeries)), None)
        self._sizes: Dict[str, deque] = {s.name: deque(maxlen=self.SIZE_HISTORY) for s in self.series}
        self._zs: Dict[str, deque] = {s.name: deque(maxlen=self.SIZE_HISTORY) for s in self.series}
        self._defaults_for_width = 0
        self._frame_no = 0
        self._aligned = any(self.calib.measured.values())
        self.last = HeadResult()
        self.series_ms: Dict[str, list] = {s.name: [0.0, 0] for s in self.series}  # totals for the log

    # ------------------------------------------------------------------ setup
    def _build(self, model_dir: Path, fuse: List[str], yolo_fallback: bool, providers) -> List[Series]:
        from ..models import ModelMissing, ensure
        from .detectors import Scrfd, Tddfa, YoloHead

        providers = list(providers)
        out: List[Series] = []
        scrfd = Scrfd(ensure("scrfd_500m.onnx", model_dir), providers)
        if "scrfd" in fuse:
            out.append(DetectorSeries("scrfd", scrfd, crop=False))
        # the crop series also seeds 3DDFA and anchors YOLO, so it runs whenever any of them do
        out.append(DetectorSeries("scrfd_crop", scrfd, crop=True))
        fused_names = [n for n in ("scrfd", "scrfd_crop") if n in fuse]
        if "tddfa" in fuse:
            try:
                tddfa = Tddfa(ensure("tddfa_mb1_120.onnx", model_dir), ensure("tddfa_param_mean_std.npz", model_dir),
                              providers)
                out.append(TddfaSeries("tddfa", tddfa, "scrfd_crop", "track"))
                fused_names.append("tddfa")
            except ModelMissing as exc:
                self._note(f"3DDFA_V2 not available, averaging without it: {exc}")
        if yolo_fallback:
            try:
                yolo = YoloHead(ensure("yolo_head_nano.onnx", model_dir), providers)
                out.append(DetectorSeries("yolo_n", yolo, crop=False, anchor="scrfd_crop"))
            except ModelMissing as exc:
                self._note(f"YOLO head not available, no fallback when the face is turned away: {exc}")
        if not fused_names:
            fused_names = ["scrfd_crop"]
        out.append(FusedSeries("fused", fused_names))
        return out

    def _note(self, msg: str) -> None:
        log.warning(msg)
        self.notes.append(msg)

    @staticmethod
    def key(s: Series) -> str:
        return f"{s.name}:{s.primary}"

    def _base(self) -> List[Series]:
        return [s for s in self.series if not isinstance(s, FusedSeries)]

    def _ensure_defaults(self, width: int) -> None:
        if width == self._defaults_for_width:
            return
        self._defaults_for_width = width
        for s in self._base():
            self.calib.ensure_default(self.key(s), focal_px(width, self.geo.hfov), REAL_SIZE[s.primary])

    # ------------------------------------------------------------------ per frame
    def process(self, frame: np.ndarray, alpha: Optional[np.ndarray] = None) -> HeadResult:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        self.geo.width, self.geo.height = w, h
        self._ensure_defaults(w)
        results: Dict[str, Measurement] = {}
        self._prefetch(frame)
        self._frame_no += 1
        for s in self.order:
            if s is self.yolo:
                face_now = any(results.get(n, Measurement()).valid for n in ("scrfd", "scrfd_crop"))
                if not self.out.fallback or (face_now and self._frame_no % self.YOLO_EVERY):
                    # Fallback off: never needed. Face visible: YOLO only has to keep
                    # learning the face/head ratio, so every few frames is plenty.
                    # Face lost: every frame (it's the only source then).
                    results[s.name] = Measurement()
                    self.series_ms[s.name][1] += 1  # log shows the average per frame, skips included
                    continue
            if isinstance(s, FusedSeries) and not self._aligned:
                m = Measurement()  # the models don't share a scale yet
            else:
                m = s.update(frame, results)
            if m.valid:
                if isinstance(s, FusedSeries):
                    m.z = 1.0 / m.size if m.size > 0 else math.nan
                else:
                    m.z = self.calib.distance(self.key(s), m.size)
                    self._sizes[s.name].append(m.size)
                    self._zs[s.name].append(m.z)
            results[s.name] = m
            acc = self.series_ms[s.name]
            acc[0] += m.ms
            acc[1] += 1
        if not self._aligned:
            self._align()

        fused = results.get(self.fused.name) if self.fused else None
        face_box = None
        for n in ("scrfd_crop", "scrfd"):
            if n in results and results[n].valid:
                face_box = results[n].box
                break
        pose = None
        if self.tddfa is not None and results.get(self.tddfa.name, Measurement()).valid:
            pose = results[self.tddfa.name].metrics
        models = int(fused.metrics.get("n", 0)) if fused is not None and fused.valid else 0
        res = self.out.step(fused, results.get(self.yolo.name) if self.yolo else None, self.geo, pose,
                            alpha, models, face_box)
        res.ms = (time.perf_counter() - t0) * 1000
        self.last = res
        return res

    def _prefetch(self, frame: np.ndarray) -> None:
        """Run every SCRFD series' region of this frame in one model call."""
        by_det: Dict[int, tuple] = {}
        for s in self.series:
            det = getattr(s, "detector", None)
            if isinstance(s, DetectorSeries) and hasattr(det, "prefetch"):
                by_det.setdefault(id(det), (det, []))[1].append(s.planned_roi(frame))
        for det, rois in by_det.values():
            if len(rois) > 1:
                t0 = time.perf_counter()
                det.prefetch(frame, rois)
                acc = self.series_ms.setdefault("scrfd_batch", [0.0, 0])
                acc[0] += (time.perf_counter() - t0) * 1000
                acc[1] += 1

    def _align(self) -> None:
        """Before calibration each model's distance rests on a guessed real size;
        scale them to agree once they have enough samples (as in headtest)."""
        base = self._base()
        meds = {}
        for s in base:
            z = [v for v in self._zs[s.name] if math.isfinite(v)]
            if len(z) >= 20:
                meds[s.name] = float(np.median(z))
        face_names = [s.name for s in base if s.name != "yolo_n"]
        if not all(n in meds for n in face_names):
            return
        ref = float(np.median([meds[n] for n in face_names]))
        for s in base:
            if s.name in meds and not self.calib.measured.get(self.key(s)):
                self.calib.k[self.key(s)] *= ref / meds[s.name]
        self._aligned = True
        log.info("Head models aligned to each other (uncalibrated): distances are approximate until calibrated")

    # ------------------------------------------------------------------ calibration and settings
    def calibrate(self, label: str, distance_m: float) -> Tuple[List[str], List[str]]:
        """Record a calibration point for every model: the median size over the
        last SIZE_HISTORY frames, standing at ``distance_m``."""
        done = []
        for s in self._base():
            if self.calib.add_point(self.key(s), label, list(self._sizes[s.name]), distance_m):
                done.append(s.name)
        self.calib.save()
        self._aligned = self._aligned or bool(done)
        self.out.reset()  # the learned YOLO ratio was in the old scale
        warnings = [w for k, w in self.calib.warnings.items()]
        for wmsg in warnings:
            log.warning(wmsg)
        log.info("Head calibration %s at %.2f m: %s", label, distance_m, ", ".join(done) or "no detections")
        return done, warnings

    def clear_calibration(self) -> None:
        self.calib.clear()
        self.calib.save()
        self._defaults_for_width = 0
        self._aligned = False
        for z in self._zs.values():
            z.clear()
        self.out.reset()

    def describe_calibration(self) -> str:
        base = self._base()
        if not base:
            return ""
        pts = self.calib.describe(self.key(base[0]))
        if pts:
            two = all(self.calib.b.get(self.key(s), 0.0) != 0.0 for s in base) and pts.count("@") >= 2
            return f"{pts} ({'2-point' if two else '1-point'})"
        return "aligned, not calibrated" if self._aligned else "not calibrated"

    def timing_text(self) -> str:
        """Average ms per model since the last call (for the bridge's log line)."""
        parts = []
        for name, acc in self.series_ms.items():
            if acc[1] and not name.startswith("fused"):
                parts.append(f"{name} {acc[0] / acc[1]:.1f}")
            acc[0], acc[1] = 0.0, 0
        return ", ".join(parts)

    def reset_tracking(self) -> None:
        for s in self.series:
            s.reset()
        self.out.reset()
