"""Distance conversion, calibration, and the noise numbers shown live.

Noise is estimated from frame-to-frame differences, which ignores slow real
movement: for white noise of std sigma, diff() has std sigma*sqrt(2). A
robust (median-based) estimate is used so a few big jumps don't hide the
everyday jitter; the jumps are counted separately as "spikes".
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


def focal_px(frame_width: int, hfov_deg: float) -> float:
    return (frame_width / 2) / math.tan(math.radians(hfov_deg) / 2)


def robust_noise(values: Iterable[float]) -> float:
    """Per-frame noise std from a run of consecutive samples (NaN = gap)."""
    v = np.asarray(list(values), np.float64)
    d = np.diff(v)
    d = d[np.isfinite(d)]
    if d.size < 5:
        return math.nan
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / math.sqrt(2))


def spike_count(values: Iterable[float], noise: float, k: float = 6.0) -> int:
    v = np.asarray(list(values), np.float64)
    d = np.abs(np.diff(v))
    d = d[np.isfinite(d)]
    if not d.size or not noise > 0:
        return 0
    return int((d > k * noise * math.sqrt(2)).sum())


class Calibration:
    """Distance from apparent size, per series.

    Model: size = K / Z + b, i.e. Z = K / (size - b). ``b`` (pixels) is the part
    of a box that doesn't scale with distance (padding, hair). One calibration
    point fixes K with b = 0. Two or more points (near and far) fit both, which
    removes the distance-dependent bias seen between models.

    Z is depth along the camera's optical axis: with the camera level, that is
    the horizontal distance from the lens plane (the wall) to the face.

    Before any point is recorded, K = focal * guessed real size, b = 0.
    """

    def __init__(self, path: Optional[Path] = None):
        self.path = path
        self.k: Dict[str, float] = {}
        self.b: Dict[str, float] = {}
        self.points: Dict[str, Dict[str, list]] = {}  # key -> label -> [distance_m, size_px]
        self.measured: Dict[str, bool] = {}
        self.warnings: Dict[str, str] = {}
        # Mounted-camera calibration (head/tracker.py): the marks' floor
        # distances and eye pixels, the solved mounting, the last verify.
        self.geometry: Dict[str, dict] = {}
        if path and path.exists():
            data = json.loads(path.read_text())
            self.geometry = data.get("geometry", {})
            self.points = {k: {lbl: list(v) for lbl, v in pts.items()} for k, pts in data.get("points", {}).items()}
            for key in self.points:
                self._fit(key)
            for key, k in data.get("k", {}).items():  # older single-point files
                if key not in self.points:
                    self.k[key], self.b[key], self.measured[key] = float(k), 0.0, True

    def ensure_default(self, key: str, focal: float, real_size: float) -> None:
        if key not in self.k:
            self.k[key] = focal * real_size
            self.b[key] = 0.0
            self.measured[key] = False

    def distance(self, key: str, size: float) -> float:
        k = self.k.get(key)
        if not k or not size > 0:
            return math.nan
        d = size - self.b.get(key, 0.0)
        return k / d if d > 0 else math.nan

    def add_point(self, key: str, label: str, sizes: Iterable[float], distance_m: float) -> bool:
        s = np.asarray([x for x in sizes if x > 0 and math.isfinite(x)])
        if s.size < 10:
            return False
        self.points.setdefault(key, {})[label] = [float(distance_m), float(np.median(s))]
        self._fit(key)
        return True

    # kept for callers of the single-point API
    def calibrate(self, key: str, sizes: Iterable[float], distance_m: float) -> bool:
        return self.add_point(key, "mid", sizes, distance_m)

    def _fit(self, key: str) -> None:
        pts = list(self.points.get(key, {}).values())
        if not pts:
            return
        if len(pts) == 1:
            d, size = pts[0]
            self.k[key], self.b[key] = size * d, 0.0
        else:
            inv = np.array([1.0 / d for d, _ in pts])
            size = np.array([sz for _, sz in pts])
            K, b = np.polyfit(inv, size, 1)  # size = K * (1/Z) + b
            # Sanity: farther must look smaller, and the fixed part can't be a
            # big share of the box. Otherwise (points recorded without moving,
            # a wrong target, distances swapped) use the single-point K instead.
            if K <= 0 or abs(b) > 0.4 * size.min() or (size.max() / size.min()) < 1.2:
                self.warnings[key] = (f"{key}: {self.describe(key)} sizes {', '.join(f'{x:.0f}' for x in size)} px "
                                      f"don't fit size = K/Z + b; using one-point calibration")
                K, b = float(np.median(size / inv)), 0.0
            else:
                self.warnings.pop(key, None)
            self.k[key], self.b[key] = float(K), float(b)
        self.measured[key] = True

    def set_distances(self, distances: Dict[str, float]) -> None:
        """Replace the distance of every point with this label (e.g. with its
        depth along a tilted camera's axis) and refit."""
        for key, pts in self.points.items():
            changed = False
            for label, z in distances.items():
                if label in pts and z > 0:
                    pts[label][0] = float(z)
                    changed = True
            if changed:
                self._fit(key)

    def describe(self, key: str) -> str:
        pts = self.points.get(key, {})
        return ",".join(f"{lbl}@{d:.2f}" for lbl, (d, _) in sorted(pts.items(), key=lambda kv: kv[1][0]))

    def clear(self) -> None:
        self.points.clear()
        self.warnings.clear()
        self.geometry = {}
        for key in list(self.measured):
            self.measured[key] = False
        self.k.clear()
        self.b.clear()

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fits = {key: {"K": self.k[key], "b": self.b[key]} for key in self.points if key in self.k}
            self.path.write_text(json.dumps({"points": self.points, "fit": fits, "geometry": self.geometry},
                                            indent=2))


def wall_coords(u: float, v: float, depth: float, width: int, height: int, focal: float,
                tilt_deg: float, cam_height: float) -> Tuple[float, float, float]:
    """Camera pixel + depth along the optical axis -> wall coordinates (metres).

    Camera at the origin of the wall, tilted down by ``tilt_deg``, principal
    point at the image centre. Returns (x, height, out):
      x       to the camera's right (the viewer's left when facing the wall)
      height  above the floor (cam_height + offset from the lens)
      out     horizontal distance out from the wall
    """
    xc = (u - width / 2) * depth / focal
    yc = (v - height / 2) * depth / focal  # image y points down
    t = math.radians(tilt_deg)
    up = -yc * math.cos(t) - depth * math.sin(t)
    out = -yc * math.sin(t) + depth * math.cos(t)
    return xc, cam_height + up, out


class Rolling:
    """Last N samples of one series, for the plot and live stats."""

    def __init__(self, n: int):
        self.z = deque(maxlen=n)
        self.size = deque(maxlen=n)
        self.ms = deque(maxlen=n)

    def push(self, z: float, size: float, ms: float) -> None:
        self.z.append(z)
        self.size.append(size)
        self.ms.append(ms)

    def tail(self, buf: deque, n: int):
        return list(buf)[-n:]

    def summary(self, n: int) -> dict:
        z = self.tail(self.z, n)
        valid = [v for v in z if math.isfinite(v)]
        noise = robust_noise(z)
        med = float(np.median(valid)) if valid else math.nan
        return {
            "z": valid[-1] if valid else math.nan,
            "noise_cm": noise * 100,
            "rel_pct": noise / med * 100 if med > 0 else math.nan,
            "spikes": spike_count(z, noise),
            "det_pct": 100 * len(valid) / max(len(z), 1),
            "ms": float(np.mean(self.tail(self.ms, n))) if self.ms else math.nan,
        }
