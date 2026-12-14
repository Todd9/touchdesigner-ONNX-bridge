"""Camera discovery and stable identification (copied from touchdesigner-rvm-bridge).

OpenCV opens cameras by index, and Windows is free to reorder those indices
whenever devices are plugged, unplugged or woken up. So the bridge never stores
an index. It stores a CameraRef (device path, USB VID/PID, name) and resolves
it to whatever index the camera has *right now*, every time it opens.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2

from .config import CameraRef

log = logging.getLogger(__name__)

BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}

# Friendly names accepted over OSC -> OpenCV property ids.
PROPERTY_IDS: Dict[str, int] = {
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
    "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION,
    "hue": cv2.CAP_PROP_HUE,
    "sharpness": cv2.CAP_PROP_SHARPNESS,
    "gamma": cv2.CAP_PROP_GAMMA,
    "gain": cv2.CAP_PROP_GAIN,
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "white_balance": cv2.CAP_PROP_WB_TEMPERATURE,
    "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "focus": cv2.CAP_PROP_FOCUS,
    "autofocus": cv2.CAP_PROP_AUTOFOCUS,
    "zoom": cv2.CAP_PROP_ZOOM,
    "backlight": cv2.CAP_PROP_BACKLIGHT,
    "pan": cv2.CAP_PROP_PAN,
    "tilt": cv2.CAP_PROP_TILT,
}

# OpenCV can't ask a camera which modes it supports, so TouchDesigner gets
# this list of common ones. The bridge reports what the camera actually
# accepted after opening.
COMMON_MODES = [
    (640, 480, 30),
    (1280, 720, 30),
    (1280, 720, 60),
    (1920, 1080, 30),
    (1920, 1080, 60),
    (2560, 1440, 30),
    (3840, 2160, 30),
]
FOURCCS = ["YUY2", "NV12", "MJPG"]


@dataclass
class DeviceInfo:
    index: int
    name: str
    path: str = ""
    vid: Optional[int] = None
    pid: Optional[int] = None

    @property
    def stable_id(self) -> str:
        """The ID TouchDesigner stores and sends back. The device path when
        Windows provides one, otherwise the name."""
        return self.path or f"name:{self.name}"

    @property
    def vidpid(self) -> str:
        if self.vid is None or self.pid is None:
            return ""
        return f"{self.vid:04X}:{self.pid:04X}"

    @property
    def label(self) -> str:
        return f"{self.name} ({self.vidpid})" if self.vidpid else self.name

    def ref(self) -> CameraRef:
        return CameraRef(path=self.path, name=self.name, vid=self.vid, pid=self.pid)


def list_devices(backend: str = "dshow") -> List[DeviceInfo]:
    """Enumerate cameras for one OpenCV backend, with names and device paths."""
    api = BACKENDS.get(backend, cv2.CAP_DSHOW)
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError:
        log.warning("cv2_enumerate_cameras not installed; camera names/paths unavailable")
        return []
    try:
        cams = enumerate_cameras(api) if sys.platform == "win32" else enumerate_cameras()
    except Exception as exc:  # backend not supported on this OS, driver hiccup...
        log.warning("Camera enumeration failed: %s", exc)
        return []
    return [DeviceInfo(c.index, c.name or f"Camera {c.index}", c.path or "", c.vid, c.pid) for c in cams]


def ref_from_id(stable_id: str, devices: List[DeviceInfo]) -> CameraRef:
    """Turn an ID sent by TouchDesigner into a CameraRef, filling in the other
    fields from the current device list when possible."""
    for d in devices:
        if d.stable_id == stable_id:
            return d.ref()
    if stable_id.startswith("name:"):
        return CameraRef(name=stable_id[5:])
    return CameraRef(path=stable_id)


def match_device(ref: CameraRef, devices: List[DeviceInfo]) -> Optional[DeviceInfo]:
    """Find the device a CameraRef points at, most specific match first:

    1. exact device path   (same camera, same USB port)
    2. same VID/PID        (same camera model, moved to another port);
                           prefers a matching name if several share VID/PID
    3. same name
    An empty ref selects the first device.
    """
    if not devices:
        return None
    if ref.is_empty():
        return devices[0]

    if ref.path:
        path = ref.path.lower()
        for d in devices:
            if d.path and d.path.lower() == path:
                return d

    if ref.vid is not None and ref.pid is not None:
        same_model = [d for d in devices if d.vid == ref.vid and d.pid == ref.pid]
        if same_model:
            for d in same_model:
                if ref.name and d.name == ref.name:
                    return d
            return same_model[0]

    if ref.name:
        for d in devices:
            if d.name == ref.name:
                return d
        lowered = ref.name.lower()
        for d in devices:
            if d.name.lower() == lowered:
                return d
    return None


def fourcc_to_str(value: float) -> str:
    v = int(value)
    if v <= 0:
        return ""
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
