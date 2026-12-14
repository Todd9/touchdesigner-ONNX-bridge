"""Shared settings: camera identity/mode and where models and logs live.

Taken from touchdesigner-rvm-bridge (same CameraRef matching rules), trimmed
to what the ONNX bridge tools need so far.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

APP_NAME = "onnx_bridge"


def _appdata_dir(env_var: str, fallback: str) -> Path:
    base = os.environ.get(env_var)
    if base:
        return Path(base) / APP_NAME
    return Path.home() / fallback / APP_NAME


def default_model_dir() -> Path:
    return _appdata_dir("LOCALAPPDATA", ".cache") / "models"


@dataclass
class CameraRef:
    """How we find "the same camera" again after Windows reorders devices.

    ``path`` is the Windows device path (includes VID/PID and the USB port), so
    it is the most specific match. ``vid``/``pid`` identify the camera model,
    and ``name`` is the friendly name as a last resort.
    """

    path: str = ""
    name: str = ""
    vid: Optional[int] = None
    pid: Optional[int] = None

    def is_empty(self) -> bool:
        return not (self.path or self.name or self.vid is not None)


@dataclass
class CameraConfig:
    ref: CameraRef = field(default_factory=CameraRef)
    backend: str = "dshow"  # "dshow" or "msmf"
    width: int = 1920
    height: int = 1080
    fps: float = 60.0
    fourcc: str = "YUY2"  # YUY2/NV12 = uncompressed, MJPG = compressed
    # UVC properties applied after opening, e.g. {"exposure": -6, "autofocus": 0}.
    properties: Dict[str, float] = field(default_factory=dict)
    # Seconds without a frame before the camera is considered lost.
    stall_timeout: float = 2.0
