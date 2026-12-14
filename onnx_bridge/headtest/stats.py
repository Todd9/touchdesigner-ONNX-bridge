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
from typing import Dict, Iterable, Optional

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
    """Distance = K / size_px per series. K defaults to focal * real size and is
    replaced by a measurement when you calibrate at a known distance."""

    def __init__(self, path: Optional[Path] = None):
        self.path = path
        self.k: Dict[str, float] = {}
        self.measured: Dict[str, bool] = {}
        if path and path.exists():
            data = json.loads(path.read_text())
            self.k = {s: float(v) for s, v in data.get("k", {}).items()}
            self.measured = {s: True for s in self.k}

    def ensure_default(self, key: str, focal: float, real_size: float) -> None:
        if key not in self.k:
            self.k[key] = focal * real_size
            self.measured[key] = False

    def distance(self, key: str, size: float) -> float:
        k = self.k.get(key)
        if not k or not size > 0:
            return math.nan
        return k / size

    def calibrate(self, key: str, sizes: Iterable[float], distance_m: float) -> bool:
        s = np.asarray([x for x in sizes if x > 0 and math.isfinite(x)])
        if s.size < 10:
            return False
        self.k[key] = float(np.median(s)) * distance_m
        self.measured[key] = True
        return True

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            measured = {s: k for s, k in self.k.items() if self.measured.get(s)}
            self.path.write_text(json.dumps({"k": measured}, indent=2))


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
