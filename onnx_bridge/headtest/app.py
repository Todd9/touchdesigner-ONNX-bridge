"""Head-distance test: run several head/face models side by side on a camera
or a recorded clip, and show how steady each one's distance estimate is.

Per frame, every series measures the head; size -> distance (metres) through
the calibration; results go to the preview window, to TouchDesigner over OSC
and to a CSV file for tools/analyze_headtest.py.
"""
from __future__ import annotations

import csv
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from ..capture import LIVE, CaptureThread
from ..config import CameraConfig
from .series import REAL_SIZE, FusedSeries, MedianSeries, Measurement, Series
from .stats import Calibration, Rolling, focal_px, robust_noise, spike_count, wall_coords

log = logging.getLogger(__name__)

COLORS = [(80, 200, 255), (0, 140, 255), (120, 255, 120), (0, 200, 0), (255, 160, 80), (255, 80, 200),
          (200, 200, 200), (60, 60, 255)]
WINDOW = "headtest  [q quit | n/c/f calibrate near/mid/far | x clear cal | [ ] tilt | space pause | 1-8 show/hide | r reset]"


class HeadTest:
    def __init__(self, series: List[Series], *, camera: Optional[CameraConfig] = None, source: str = "",
                 hfov: float = 78.0, calib_path: Optional[Path] = None, calib_distance: float = 1.5,
                 calib_near: float = 0.9, calib_far: float = 2.4, tilt: float = 15.0, cam_height: float = 2.13,
                 csv_path: Optional[Path] = None, osc_target: Optional[tuple] = None, preview: bool = True,
                 history: int = 600, stats_window: int = 60):
        self.series = series
        self.order = _dependency_order(series)  # display order stays as given
        self.camera = camera
        self.source = source
        self.hfov = hfov
        self.calib = Calibration(calib_path)
        self.calib_distance = calib_distance
        self.calib_points = {"near": calib_near, "mid": calib_distance, "far": calib_far}
        self.tilt = tilt
        self.cam_height = cam_height
        self._frame_size = (0, 0)
        self.csv_path = csv_path
        self.preview = preview
        self.stats_window = stats_window
        self.rolling = {s.name: Rolling(history) for s in series}
        self.visible = {s.name: True for s in series}
        self.history_all: Dict[str, List[float]] = {s.name: [] for s in series}
        self.ms_all: Dict[str, List[float]] = {s.name: [] for s in series}
        self.focal = 0.0
        self.paused = False
        self._aligned = False
        self._frames = 0
        self.osc = None
        if osc_target:
            from pythonosc.udp_client import SimpleUDPClient
            self.osc = SimpleUDPClient(*osc_target)
        self._csv_file = None
        self._csv = None
        self._last_log = time.perf_counter()

    # ------------------------------------------------------------------ helpers
    def key(self, s: Series) -> str:
        return f"{s.name}:{s.primary}"

    def _setup(self, width: int) -> None:
        self.focal = focal_px(width, self.hfov)
        log.info("tilt %.1f deg, camera height %.2f m, focal %.0f px (hfov %g)", self.tilt, self.cam_height,
                 self.focal, self.hfov)
        for s in self.series:
            if not _derived(s):
                self.calib.ensure_default(self.key(s), self.focal, REAL_SIZE[s.primary])
        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._csv_file = open(self.csv_path, "w", newline="")
            self._csv = csv.writer(self._csv_file)
            for s in self.series:
                if isinstance(s, FusedSeries):
                    self._csv_file.write(f"# {s.name} = average of {','.join(s.sources)}\n")
                elif isinstance(s, MedianSeries):
                    self._csv_file.write(f"# {s.name} = median of {s.source}\n")
            header = ["frame", "t"]
            for s in self.series:
                header += [f"{s.name}_{c}" for c in ("valid", "x", "y", "score", "size", "z", "ms",
                                                     "wall_x", "wall_height", "wall_out")]
                header += [f"{s.name}_{m}" for m in s.metric_names]
            self._csv.writerow(header)
            log.info("Logging to %s", self.csv_path)

    # ------------------------------------------------------------------ per frame
    def wall(self, m: Measurement):
        if not m.valid or not m.z > 0:
            return math.nan, math.nan, math.nan
        w, h = self._frame_size
        return wall_coords(m.x, m.y, m.z, w, h, self.focal, self.tilt, self.cam_height)

    def process(self, frame: np.ndarray, index: int, t: float) -> Dict[str, Measurement]:
        self._frame_size = (frame.shape[1], frame.shape[0])
        results: Dict[str, Measurement] = {}
        for s in self.order:
            if _derived(s) and not self._fusable(s):
                m = Measurement()  # sources not on a common scale yet (see _align)
            else:
                m = s.update(frame, results)
            m.z = self.z_of(s, m)
            results[s.name] = m
        row = [index, f"{t:.4f}"]
        for s in self.series:
            m = results[s.name]
            z = m.z
            self.rolling[s.name].push(z, m.size if m.valid else math.nan, m.ms)
            self.history_all[s.name].append(z)
            self.ms_all[s.name].append(m.ms)
            wx, wh, wo = self.wall(m)
            row += [int(m.valid), _f(m.x), _f(m.y), _f(m.score), _f(m.size), _f(z), f"{m.ms:.2f}",
                    _f(wx), _f(wh), _f(wo)]
            row += [_f(m.metrics.get(k, math.nan)) for k in s.metric_names]
            if self.osc:
                self._send_osc(s, m, z, frame.shape)
        if self._csv:
            self._csv.writerow(row)
        self._frames += 1
        if not self._aligned:
            self._align()
        return results

    def _fusable(self, s: Series) -> bool:
        return self._aligned or self._calibrated(s)

    def _calibrated(self, s: Series) -> bool:
        if _derived(s):
            byname = {x.name: x for x in self.series}
            return all(self._calibrated(byname[n]) for n in s.sources if n in byname)
        return bool(self.calib.measured.get(self.key(s)))

    def z_of(self, s: Series, m: Measurement) -> float:
        if not m.valid:
            return math.nan
        if _derived(s):  # already a distance; follows its sources' calibration
            return 1.0 / m.size if m.size > 0 else math.nan
        return self.calib.distance(self.key(s), m.size)

    def _align(self) -> None:
        """Until you calibrate, each series' distance rests on a guessed real
        size, so they disagree. Once there's enough data, scale the uncalibrated
        series so their medians match: then the plot overlays and the cm noise
        figures are comparable. (Relative noise doesn't depend on this.)"""
        meds = {}
        base = [s for s in self.series if not _derived(s)]
        for s in base:
            z = np.array(self.rolling[s.name].z, np.float64)
            z = z[np.isfinite(z)]
            if z.size >= 20:
                meds[s.name] = float(np.median(z))
        if len(meds) < len(base) and self._frames < 120:
            return
        if not meds:
            return
        ref = float(np.median(list(meds.values())))
        for s in self.series:
            key = self.key(s)
            if s.name not in meds or self.calib.measured.get(key) or _derived(s):
                continue
            f = ref / meds[s.name]
            self.calib.k[key] *= f
            r = self.rolling[s.name]
            r.z = type(r.z)((v * f for v in r.z), maxlen=r.z.maxlen)
            self.history_all[s.name] = [v * f for v in self.history_all[s.name]]
        self._aligned = True

    def _send_osc(self, s: Series, m: Measurement, z: float, shape) -> None:
        base = f"/headtest/{s.name}"
        h, w = shape[:2]
        self.osc.send_message(f"{base}/valid", int(m.valid))
        if not m.valid:
            return
        self.osc.send_message(f"{base}/z", float(z))  # depth along the camera axis
        wx, wh, wo = self.wall(m)
        if math.isfinite(wo):
            self.osc.send_message(f"{base}/wall_x", float(wx))
            self.osc.send_message(f"{base}/wall_height", float(wh))
            self.osc.send_message(f"{base}/wall_out", float(wo))
        self.osc.send_message(f"{base}/u", float(m.x / w))
        self.osc.send_message(f"{base}/v", float(1 - m.y / h))  # TD-style: 0 at the bottom
        self.osc.send_message(f"{base}/size", float(m.size))
        for k in ("yaw", "pitch", "roll"):
            if k in m.metrics:
                self.osc.send_message(f"{base}/{k}", float(m.metrics[k]))

    def calibrate(self, label: str = "mid") -> None:
        """Record a calibration point for every series: the median size over the
        last stats_window frames, at the distance set for ``label``."""
        d = self.calib_points[label]
        done = []
        for s in self.series:
            if _derived(s):
                continue
            sizes = list(self.rolling[s.name].size)[-self.stats_window:]
            if self.calib.add_point(self.key(s), label, sizes, d):
                done.append(s.name)
        self.calib.save()
        log.info("Calibration point %s at %.2f m: %s", label, d, ", ".join(done) or "nothing (no detections)")
        for w in self.calib.warnings.values():
            log.warning(w)
        for s in self.series:
            key = self.key(s)
            if not _derived(s) and self.calib.measured.get(key):
                log.info("  %-14s K=%.1f b=%.1f px  [%s]", s.name, self.calib.k[key], self.calib.b[key],
                         self.calib.describe(key))

    def _log_stats(self) -> None:
        now = time.perf_counter()
        if now - self._last_log < 5:
            return
        self._last_log = now
        parts = []
        for s in self.series:
            st = self.rolling[s.name].summary(self.stats_window)
            parts.append(f"{s.name} z={st['z']:.2f} noise={st['noise_cm']:.1f}cm det={st['det_pct']:.0f}%")
        log.info(" | ".join(parts))

    # ------------------------------------------------------------------ drawing
    def draw(self, frame: np.ndarray, results: Dict[str, Measurement], status: str) -> np.ndarray:
        W, FH, PH, SW = 1440, 540, 360, 480
        fw = W - SW
        scale = min(fw / frame.shape[1], FH / frame.shape[0])
        small = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        canvas = np.full((FH + PH, W, 3), 24, np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        view = canvas[:small.shape[0], :small.shape[1]]  # drawing here clips at the image edge

        def pt(x, y):
            return int(x * scale), int(y * scale)

        for i, s in enumerate(self.series):
            m = results.get(s.name)
            if not self.visible[s.name] or m is None or not m.valid:
                continue
            c = COLORS[i % len(COLORS)]
            if m.roi is not None:
                cv2.rectangle(view, pt(*m.roi[:2]), pt(*m.roi[2:]), c, 1, cv2.LINE_AA)
            if m.box is not None:
                cv2.rectangle(view, pt(*m.box[:2]), pt(*m.box[2:]), c, 2, cv2.LINE_AA)
            if m.kps is not None:
                for k in m.kps:
                    cv2.circle(view, pt(*k), 2, c, -1, cv2.LINE_AA)
            cv2.drawMarker(view, pt(m.x, m.y), c, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

        # stats panel, one column at a time so the numbers line up
        x0 = fw + 12
        _text(canvas, status, (x0, 24), (220, 220, 220), 0.5)
        _text(canvas, f"last {self.stats_window} frames; noise = frame-to-frame jitter", (x0, 46), (150, 150, 150), 0.42)
        cols = [("series", 0), ("metric", 128), ("z m", 188), ("noise", 236), ("rel", 296), ("spk", 342),
                ("det%", 378), ("ms", 424)]
        for label, dx in cols:
            _text(canvas, label, (x0 + dx, 74), (150, 150, 150), 0.42)
        for i, s in enumerate(self.series):
            st = self.rolling[s.name].summary(self.stats_window)
            c = COLORS[i % len(COLORS)] if self.visible[s.name] else (90, 90, 90)
            cal = "*" if self._calibrated(s) else ""
            vals = [f"{i + 1} {s.name}", s.primary, f"{st['z']:.2f}{cal}", f"{st['noise_cm']:.2f}cm",
                    f"{st['rel_pct']:.2f}%", str(st["spikes"]), f"{st['det_pct']:.0f}", f"{st['ms']:.1f}"]
            for (label, dx), v in zip(cols, vals):
                _text(canvas, v, (x0 + dx, 100 + 24 * i), c, 0.45)
        y = 100 + 24 * len(self.series) + 16
        first = next((s for s in self.series if not _derived(s)), None)
        pts = self.calib.describe(self.key(first)) if first else ""
        if pts:
            note = f"* calibrated: {pts} m"
        elif self._aligned:
            note = "uncalibrated: series scaled to agree"
        else:
            note = f"uncalibrated (hfov {self.hfov:g})"
        cp = self.calib_points
        best = next((s for s in reversed(self.series) if _derived(s)), first)
        wall = ""
        if best is not None and best.name in results:
            wx, wh, wo = self.wall(results[best.name])
            if math.isfinite(wo):
                wall = f"{best.name}: x {wx:+.2f}  height {wh:.2f}  out {wo:.2f} m"
        for line in (note, f"keys N/C/F record near {cp['near']:.2f} / mid {cp['mid']:.2f} / far {cp['far']:.2f} m, X clears",
                     f"z = depth along camera axis; wall coords use tilt {self.tilt:.1f} deg ([ ]),",
                     f"camera height {self.cam_height:.2f} m", wall,
                     "rel = noise / distance: compare series with this", "spk = jumps over 6x the noise"):
            _text(canvas, line, (x0, y), (130, 130, 130), 0.42)
            y += 20

        self._draw_plot(canvas[FH:, :], )
        return canvas

    def _draw_plot(self, area: np.ndarray) -> None:
        h, w = area.shape[:2]
        left, right, top, bottom = 50, 10, 10, 20
        pw, ph = w - left - right, h - top - bottom
        data = {s.name: np.array(self.rolling[s.name].z, np.float64) for s in self.series if self.visible[s.name]}
        vals = np.concatenate([d[np.isfinite(d)] for d in data.values()]) if data else np.array([])
        if vals.size == 0:
            _text(area, "no detections yet", (left + 10, top + 30), (150, 150, 150), 0.5)
            return
        lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
        mid, span = (lo + hi) / 2, max(hi - lo, 0.3) * 1.15
        lo, hi = mid - span / 2, mid + span / 2
        step = 0.05 if span < 0.5 else 0.1 if span < 1.2 else 0.25
        g = math.ceil(lo / step) * step
        while g <= hi:
            yy = top + int((hi - g) / (hi - lo) * ph)
            cv2.line(area, (left, yy), (w - right, yy), (55, 55, 55), 1)
            _text(area, f"{g:.2f}", (4, yy + 4), (140, 140, 140), 0.4)
            g += step
        n = max(len(d) for d in data.values())
        cap = self.rolling[self.series[0].name].z.maxlen
        for i, s in enumerate(self.series):
            if s.name not in data:
                continue
            d = data[s.name]
            xs = left + (np.arange(len(d)) + (cap - n)) * pw / max(cap - 1, 1)
            ys = top + (hi - d) / (hi - lo) * ph
            seg = []
            for x, yv in zip(xs, ys):
                if math.isfinite(yv):
                    seg.append((int(x), int(np.clip(yv, -1000, 2000))))
                elif seg:
                    _poly(area, seg, COLORS[i % len(COLORS)])
                    seg = []
            _poly(area, seg, COLORS[i % len(COLORS)])
        _text(area, "distance (m), newest on the right", (left, h - 5), (140, 140, 140), 0.4)

    def handle_key(self, k: int) -> bool:
        if k in (ord("q"), 27):
            return False
        if k in (ord("c"), ord("C")):
            self.calibrate("mid")
        elif k in (ord("n"), ord("N")):
            self.calibrate("near")
        elif k in (ord("f"), ord("F")):
            self.calibrate("far")
        elif k in (ord("x"), ord("X")):
            self.calib.clear()
            self.calib.save()
            self._aligned = False
            for s in self.series:
                if not _derived(s):
                    self.calib.ensure_default(self.key(s), self.focal, REAL_SIZE[s.primary])
            log.info("Calibration cleared")
        elif k in (ord("["), ord("]")):
            self.tilt += 0.5 if k == ord("]") else -0.5
            log.info("tilt %.1f deg", self.tilt)
        elif k == ord(" "):
            self.paused = not self.paused
        elif k in (ord("r"), ord("R")):
            for s in self.series:
                s.reset()
                self.rolling[s.name].z.clear()
                self.rolling[s.name].size.clear()
                self.rolling[s.name].ms.clear()
        elif ord("1") <= k <= ord("8"):
            i = k - ord("1")
            if i < len(self.series):
                n = self.series[i].name
                self.visible[n] = not self.visible[n]
        return True

    # ------------------------------------------------------------------ sources
    def run(self) -> None:
        try:
            if self.source:
                self._run_file(Path(self.source))
            else:
                self._run_camera()
        finally:
            if self._csv_file:
                self._csv_file.close()
            if self.preview:
                cv2.destroyAllWindows()
            self.print_summary()

    def _show(self, frame, results, status) -> bool:
        if not self.preview:
            return True
        cv2.imshow(WINDOW, self.draw(frame, results, status))
        while True:
            k = cv2.waitKey(1) & 0xFF
            if k != 255 and not self.handle_key(k):
                return False
            if not self.paused:
                return True
            time.sleep(0.02)

    def _run_file(self, path: Path) -> None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SystemExit(f"could not open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        index = 0
        t_start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index == 0:
                self._setup(frame.shape[1])
                log.info("%s: %dx%d @ %g fps, %d frames", path.name, frame.shape[1], frame.shape[0], fps, total)
            results = self.process(frame, index, index / fps)
            status = f"{path.name}  frame {index + 1}/{total}"
            if not self._show(frame, results, status):
                break
            if not self.preview and index % 300 == 0 and index:
                rate = index / (time.perf_counter() - t_start)
                log.info("frame %d/%d (%.0f fps)", index, total, rate)
            index += 1
        cap.release()

    def _run_camera(self) -> None:
        cap = CaptureThread(self.camera or CameraConfig(), on_status=lambda s, m: log.info("camera %s: %s", s, m))
        cap.start()
        seq, index, t0 = 0, 0, None
        try:
            while True:
                seq, frame, ft = cap.wait_frame(seq)
                if frame is None or cap.state != LIVE:
                    if self.preview and (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
                        break
                    continue
                if t0 is None:
                    t0 = ft
                    self._setup(frame.shape[1])
                results = self.process(frame, index, ft - t0)
                self._log_stats()
                status = f"camera {cap.info.width}x{cap.info.height} {cap.measured_fps:.0f} fps"
                if not self._show(frame, results, status):
                    break
                index += 1
        finally:
            cap.stop()
            cap.join(timeout=2)

    def print_summary(self) -> None:
        if not any(self.history_all.values()):
            return
        print("\nWhole run (noise = robust frame-to-frame jitter; see tools/analyze_headtest.py for still segments)")
        print(f"{'series':<16}{'metric':<8}{'det%':>6}{'median z':>10}{'noise':>9}{'rel':>7}{'spikes':>8}{'ms':>7}")
        for s in self.series:
            z = np.array(self.history_all[s.name])
            valid = z[np.isfinite(z)]
            noise = robust_noise(z)
            med = float(np.median(valid)) if valid.size else math.nan
            print(f"{s.name:<16}{s.primary:<8}{100 * valid.size / max(z.size, 1):6.1f}{med:9.2f}m"
                  f"{noise * 100:7.2f}cm{noise / med * 100 if med else math.nan:6.2f}%"
                  f"{spike_count(z, noise):8d}{np.mean(self.ms_all[s.name]):7.1f}")


def _derived(s: Series) -> bool:
    """Series computed from other series' distances (no size of their own to calibrate)."""
    return isinstance(s, (FusedSeries, MedianSeries))


def _dependency_order(series: List[Series]) -> List[Series]:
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


def _f(v: float) -> str:
    return "" if v is None or not math.isfinite(v) else f"{v:.3f}"


def _text(img, s, org, color, size=0.5):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _poly(img, pts, color):
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, 1, cv2.LINE_AA)
    elif len(pts) == 1:
        cv2.circle(img, pts[0], 1, color, -1)
