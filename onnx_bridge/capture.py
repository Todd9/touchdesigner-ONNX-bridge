"""Camera capture thread with automatic reconnection.

All VideoCapture calls happen on this one thread (OpenCV capture objects are
not thread-safe). Other threads ask for changes through a command queue, and
read frames with ``wait_frame``, which always returns the newest frame and
drops older ones, so latency never builds up.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from .cameras import BACKENDS, PROPERTY_IDS, DeviceInfo, fourcc_to_str, list_devices, match_device
from .config import CameraConfig, CameraRef

log = logging.getLogger(__name__)

# States reported to TouchDesigner
CONNECTING = "connecting"
LIVE = "live"
LOST = "lost"
ERROR = "error"
STOPPED = "stopped"


@dataclass
class CaptureInfo:
    """What actually got opened (may differ from what was requested)."""

    device: Optional[DeviceInfo] = None
    width: int = 0
    height: int = 0
    fps: float = 0.0
    fourcc: str = ""
    properties: Dict[str, float] = field(default_factory=dict)


StatusCallback = Callable[[str, str], None]
InfoCallback = Callable[[CaptureInfo], None]


class CaptureThread(threading.Thread):
    def __init__(self, cfg: CameraConfig, source_file: str = "",
                 on_status: Optional[StatusCallback] = None,
                 on_info: Optional[InfoCallback] = None):
        super().__init__(name="capture", daemon=True)
        self.cfg = cfg
        self.source_file = source_file
        self._on_status = on_status or (lambda s, m: None)
        self._on_info = on_info or (lambda i: None)

        self._cmds: "queue.Queue[Tuple[str, tuple]]" = queue.Queue()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._frame_time = 0.0

        self.state = STOPPED
        self.info = CaptureInfo()
        self.measured_fps = 0.0
        self._cap: Optional[cv2.VideoCapture] = None

    # ---- public API (any thread) ---------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def select_device(self, ref: CameraRef) -> None:
        self._post("select", (ref,))

    def set_mode(self, width: int, height: int, fps: float, fourcc: str = "") -> None:
        self._post("mode", (int(width), int(height), float(fps), fourcc))

    def set_property(self, name: str, value: float) -> None:
        self._post("prop", (name, float(value)))

    def open_settings_dialog(self) -> None:
        self._post("dialog")

    def reopen(self) -> None:
        self._post("reopen")

    def wait_frame(self, last_seq: int, timeout: float = 0.5) -> Tuple[int, Optional[np.ndarray], float]:
        """Block until a frame newer than ``last_seq`` exists; return the newest."""
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._seq, self._frame, self._frame_time

    # ---- thread ----------------------------------------------------------------
    def run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            self._handle_commands()
            if self._cap is None:
                if self._open():
                    backoff = 0.5
                else:
                    self._sleep(backoff)
                    backoff = min(backoff * 2, 5.0)
                continue
            self._read_one()
        self._close()
        self._set_state(STOPPED, "")

    def _sleep(self, seconds: float) -> None:
        # Sleep, but wake up early for commands or stop.
        self._wake.wait(seconds)
        self._wake.clear()

    def _post(self, cmd: str, args: tuple = ()) -> None:
        self._cmds.put((cmd, args))
        self._wake.set()

    def _set_state(self, state: str, msg: str) -> None:
        if state != self.state or msg:
            log.info("camera %s %s", state, msg)
        self.state = state
        self._on_status(state, msg)

    # ---- open / close -------------------------------------------------------------
    def _open(self) -> bool:
        if self.source_file:
            return self._open_file()
        self._set_state(CONNECTING, self.cfg.ref.name or "first available camera")
        devices = list_devices(self.cfg.backend)
        dev = match_device(self.cfg.ref, devices)
        if dev is None:
            if devices:
                msg = f"'{self.cfg.ref.name or self.cfg.ref.path}' not found ({len(devices)} other camera(s) present)"
            else:
                msg = "no cameras found"
            self._set_state(LOST, msg)
            return False

        api = BACKENDS.get(self.cfg.backend, cv2.CAP_DSHOW)
        cap = cv2.VideoCapture(dev.index, api)
        if not cap.isOpened():
            cap.release()
            self._set_state(ERROR, f"could not open {dev.label} (in use by another app?)")
            return False

        # Order matters for DirectShow: format first, then size, then rate.
        if self.cfg.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.cfg.fourcc[:4].ljust(4)))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for name, value in self.cfg.properties.items():
            self._apply_property(cap, name, value)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            self._set_state(ERROR, f"{dev.label} opened but sent no frames (mode not supported?)")
            return False

        self._cap = cap
        # Remember the full identity of what we matched, so a later reorder or
        # a port change still finds it.
        self.cfg.ref = dev.ref()
        self.info = CaptureInfo(
            device=dev,
            width=frame.shape[1],
            height=frame.shape[0],
            fps=cap.get(cv2.CAP_PROP_FPS),
            fourcc=fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
            properties=self._read_properties(cap),
        )
        if (self.info.width, self.info.height) != (self.cfg.width, self.cfg.height):
            log.warning("Requested %dx%d, camera gave %dx%d", self.cfg.width, self.cfg.height,
                        self.info.width, self.info.height)
        self._publish(frame)
        self._set_state(LIVE, f"{dev.label} {self.info.width}x{self.info.height}@{self.info.fps:g} {self.info.fourcc}")
        self._on_info(self.info)
        return True

    def _open_file(self) -> bool:
        path = Path(self.source_file)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self._set_state(ERROR, f"could not open file {path}")
            return False
        ok, frame = cap.read()
        if not ok:
            cap.release()
            self._set_state(ERROR, f"no frames in {path}")
            return False
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.info = CaptureInfo(device=DeviceInfo(-1, path.name, str(path)), width=frame.shape[1],
                                height=frame.shape[0], fps=fps, fourcc="file")
        self._file_period = 1.0 / fps
        self._file_next = time.perf_counter()
        self._publish(frame)
        self._set_state(LIVE, f"file {path.name} {frame.shape[1]}x{frame.shape[0]}@{fps:g}")
        self._on_info(self.info)
        return True

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ---- reading -------------------------------------------------------------------
    def _read_one(self) -> None:
        cap = self._cap
        if self.source_file:
            # Pace file playback to its frame rate and loop at the end.
            delay = self._file_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            self._file_next = max(self._file_next + self._file_period, time.perf_counter() - self._file_period)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if ok:
                self._publish(frame)
            return

        ok, frame = cap.read()
        if ok and frame is not None:
            self._publish(frame)
            return
        if time.perf_counter() - self._frame_time > self.cfg.stall_timeout:
            self._close()
            self._set_state(LOST, "camera stopped sending frames; reconnecting")
        else:
            time.sleep(0.005)

    def _publish(self, frame: np.ndarray) -> None:
        now = time.perf_counter()
        with self._cond:
            if self._frame_time:
                dt = now - self._frame_time
                if dt > 0:
                    inst = 1.0 / dt
                    self.measured_fps = inst if self.measured_fps == 0 else self.measured_fps * 0.9 + inst * 0.1
            self._frame = frame
            self._seq += 1
            self._frame_time = now
            self._cond.notify_all()

    # ---- commands -----------------------------------------------------------------
    def _handle_commands(self) -> None:
        while True:
            try:
                cmd, args = self._cmds.get_nowait()
            except queue.Empty:
                return
            try:
                self._run_command(cmd, args)
            except Exception as exc:
                log.exception("camera command %s failed", cmd)
                self._set_state(self.state, f"{cmd} failed: {exc}")

    def _run_command(self, cmd: str, args: tuple) -> None:
        if cmd == "select":
            (ref,) = args
            if self._cap is not None and self._is_current(ref):
                return  # already on that camera; don't interrupt the feed
            self.cfg.ref = ref
            self._close()
        elif cmd == "mode":
            w, h, fps, fourcc = args
            fourcc = fourcc or self.cfg.fourcc
            same = (w, h, fps, fourcc) == (self.cfg.width, self.cfg.height, self.cfg.fps, self.cfg.fourcc)
            if same and self._cap is not None:
                return
            self.cfg.width, self.cfg.height, self.cfg.fps, self.cfg.fourcc = w, h, fps, fourcc
            self._close()
        elif cmd == "reopen":
            self._close()
        elif cmd == "prop":
            name, value = args
            self.cfg.properties[name] = value
            if self._cap is not None:
                self._apply_property(self._cap, name, value)
                self.info.properties = self._read_properties(self._cap)
                self._on_info(self.info)
        elif cmd == "dialog":
            if self._cap is not None:
                # DirectShow only: opens the driver's own property page.
                self._cap.set(cv2.CAP_PROP_SETTINGS, 1)

    def _is_current(self, ref: CameraRef) -> bool:
        dev = self.info.device
        if dev is None:
            return False
        if ref.path:
            return bool(dev.path) and ref.path.lower() == dev.path.lower()
        if ref.is_empty():
            return True
        return match_device(ref, [dev]) is dev

    @staticmethod
    def _apply_property(cap: cv2.VideoCapture, name: str, value: float) -> None:
        prop = PROPERTY_IDS.get(name)
        if prop is None:
            log.warning("Unknown camera property %r (known: %s)", name, ", ".join(PROPERTY_IDS))
            return
        if not cap.set(prop, float(value)):
            log.info("Camera did not accept %s=%s", name, value)

    @staticmethod
    def _read_properties(cap: cv2.VideoCapture) -> Dict[str, float]:
        out = {}
        for name, prop in PROPERTY_IDS.items():
            try:
                v = cap.get(prop)
            except cv2.error:
                continue
            if v != -1:  # -1 usually means "not supported"
                out[name] = float(v)
        return out
