"""Configuration for the ONNX bridge (RVM matting + head tracking).

Settings live in a JSON file so the bridge can come back up after a reboot
with the same camera, mode and model. Anything TouchDesigner changes over OSC
can be written back with the /bridge/save command.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

APP_NAME = "onnx_bridge"


def _appdata_dir(env_var: str, fallback: str) -> Path:
    base = os.environ.get(env_var)
    if base:
        return Path(base) / APP_NAME
    return Path.home() / fallback / APP_NAME


def default_config_path() -> Path:
    return _appdata_dir("APPDATA", ".config") / "config.json"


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
    # Values are driver-specific; see cameras.PROPERTY_IDS for the names.
    properties: Dict[str, float] = field(default_factory=dict)
    # Seconds without a frame before the camera is considered lost.
    stall_timeout: float = 2.0


@dataclass
class ModelConfig:
    variant: str = "mobilenetv3"  # "mobilenetv3" or "resnet50"
    precision: str = "fp16"  # "fp16" or "fp32"
    # Ordered preference; unavailable providers are skipped. Add
    # "TensorrtExecutionProvider" at the front for extra speed if TensorRT is
    # installed (the first run builds an engine, which can take minutes).
    providers: list = field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    downsample_ratio: float = 0.25  # RVM docs: 0.25 portrait / 0.4 full body at 1080p
    model_dir: str = ""  # empty = default cache dir
    # Optional explicit .onnx path (overrides variant/precision download).
    model_path: str = ""


@dataclass
class SpoutConfig:
    enabled: bool = True
    sender_name: str = "ONNX_Bridge"
    # "camera": original camera colours + RVM alpha.
    # "foreground": RVM's predicted foreground colour (removes background colour
    #               spill on edges) + alpha. Costs an extra GPU->CPU copy.
    rgb_source: str = "camera"
    invert: bool = False  # flip vertically if the image arrives upside down
    premultiply: bool = False


@dataclass
class VirtualCamConfig:
    enabled: bool = False
    backend: str = ""  # "" = auto, "obs" or "unitycapture"
    device: str = ""  # backend-specific device name; "" = default
    # "raw" = untouched camera, "matted" = person over colour,
    # "alpha" = person with alpha (Unity Capture driver only)
    mode: str = "raw"
    color: list = field(default_factory=lambda: [0, 255, 0])  # RGB background for "matted"


@dataclass
class HeadConfig:
    """Head tracking: where the viewer's head is, in metres, for a head-coupled
    camera. See onnx_bridge/head/tracker.py."""

    enabled: bool = True
    # Distance comes from the average of these (SCRFD face box full frame,
    # SCRFD on a crop, 3DDFA_V2 face scale). YOLO head boxes carry it on while
    # the face isn't visible.
    fuse: list = field(default_factory=lambda: ["scrfd", "scrfd_crop", "tddfa"])
    yolo_fallback: bool = True
    median: int = 5  # frames in the running median that removes one-frame spikes (1 = off)
    # Camera mounting, for the wall coordinates (head/geometry.py): tilt is
    # degrees down from level, yaw positive toward the camera's right, roll
    # positive = the camera's right side up. Calibration can measure them.
    tilt: float = 15.0
    yaw: float = 0.0
    roll: float = 0.0
    cam_height: float = 2.13  # lens height above the floor, metres
    hfov: float = 78.0  # horizontal field of view, degrees
    # Distances (metres, wall to face, on the line straight out from the lens)
    # for the near/far calibration points and the mid verify point.
    calib_near: float = 0.9
    calib_mid: float = 1.5
    calib_far: float = 2.4
    calib_file: str = ""  # "" = head_calibration.json next to the config file
    # Eye height of the person calibrating, metres. Set it to calibrate with the
    # camera mounted (its tilt/yaw/roll are then measured); 0 = calibrate level.
    eye_height: float = 0.0
    # Drop a detection when last frame's RVM matte says nobody is at the head's centre.
    matte_check: bool = False
    data_port: int = 7402  # head data goes to osc.td_host on this port, every frame
    providers: list = field(default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])


@dataclass
class OscConfig:
    listen_host: str = "127.0.0.1"
    listen_port: int = 7400
    td_host: str = "127.0.0.1"
    td_port: int = 7401
    heartbeat_interval: float = 0.5


@dataclass
class BridgeConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    spout: SpoutConfig = field(default_factory=SpoutConfig)
    virtualcam: VirtualCamConfig = field(default_factory=VirtualCamConfig)
    osc: OscConfig = field(default_factory=OscConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    matting_enabled: bool = True
    # Optional test source instead of a camera: a video file path that loops.
    source_file: str = ""

    # ---- persistence -------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> "BridgeConfig":
        if not path.exists():
            log.info("No config at %s, using defaults", path)
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not read config %s (%s); using defaults", path, exc)
            return cls()
        return _from_dict(cls, data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)
        log.info("Saved config to %s", path)


def _from_dict(cls, data: Any):
    """Build a (nested) dataclass from a dict, ignoring unknown keys so old or
    hand-edited config files keep working."""
    if not isinstance(data, dict):
        return cls()
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = f.type if not isinstance(f.type, str) else _resolve(f.type)
        if ftype is not None and is_dataclass(ftype):
            kwargs[f.name] = _from_dict(ftype, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


_DATACLASSES = {
    "CameraRef": CameraRef,
    "CameraConfig": CameraConfig,
    "ModelConfig": ModelConfig,
    "SpoutConfig": SpoutConfig,
    "VirtualCamConfig": VirtualCamConfig,
    "OscConfig": OscConfig,
    "HeadConfig": HeadConfig,
}


def _resolve(type_name: str):
    return _DATACLASSES.get(type_name)
