"""Frame outputs: Spout (RGBA to TouchDesigner) and an optional virtual webcam."""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)

GL_RGBA = 0x1908  # standard order; GL_BGRA was read as RGBA by receivers (R/B swapped)


def make_rgba(bgr: np.ndarray, alpha: np.ndarray, premultiply: bool = False) -> np.ndarray:
    """CPU fallback (used for premultiplied output or when matting is off)."""
    if premultiply:
        a3 = cv2.merge([alpha, alpha, alpha])
        bgr = cv2.multiply(bgr, a3, scale=1.0 / 255.0)
    b, g, r = cv2.split(bgr)
    return cv2.merge([r, g, b, alpha])


class SpoutOutput:
    """Sends RGBA frames as a Spout sender. Windows only (needs SpoutGL)."""

    def __init__(self, sender_name: str, invert: bool = False):
        try:
            import SpoutGL  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("SpoutGL is not installed (pip install SpoutGL); Spout works on Windows only") from exc
        self._SpoutGL = SpoutGL
        self.invert = invert
        self._sender = None
        self.sender_name = ""
        self.set_name(sender_name)

    def set_name(self, name: str) -> None:
        if name == self.sender_name and self._sender is not None:
            return
        self.close()
        self._sender = self._SpoutGL.SpoutSender()
        self._sender.setSenderName(name)
        self.sender_name = name
        log.info("Spout sender '%s' ready", name)

    def send(self, rgba: np.ndarray) -> bool:
        if self._sender is None:
            return False
        frame = np.ascontiguousarray(rgba)
        h, w = frame.shape[:2]
        ok = self._sender.sendImage(frame, w, h, GL_RGBA, self.invert, 0)
        self._sender.setFrameSync(self.sender_name)
        return bool(ok)

    def close(self) -> None:
        if self._sender is not None:
            try:
                self._sender.releaseSender()
            except Exception:  # pragma: no cover - best effort on shutdown
                pass
            self._sender = None


class VirtualCamOutput:
    """Optional virtual webcam via pyvirtualcam.

    mode "raw":    the untouched camera image (best for MediaPipe tracking)
    mode "matted": the person composited over a solid colour
    mode "alpha":  the person with a real alpha channel. Needs the Unity
                   Capture driver, which offers frames as ARGB32 to apps that
                   ask for it. Apps that ignore alpha just see the camera image.

    Drivers: Unity Capture takes RGBA input, so the bridge hands it a frame the
    GPU has already built (fastest). OBS Virtual Camera only takes 3-channel
    input and can't carry alpha. With no backend configured, Unity Capture is
    tried first, then whatever pyvirtualcam finds.
    """

    ALPHA_BACKEND = "unitycapture"
    # rgba_key meaning "fully opaque camera image": valid for every mode.
    OPAQUE = "opaque"
    # Image the GPU should prepare for each mode when the driver takes RGBA.
    GPU_KEYS = {"raw": "rgba_raw_u8", "matted": "rgba_matted_u8", "alpha": "rgba_cam_u8"}

    def __init__(self, backend: str = "", device: str = "", mode: str = "raw",
                 color: Sequence[int] = (0, 255, 0)):
        try:
            import pyvirtualcam  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("pyvirtualcam is not installed (pip install pyvirtualcam)") from exc
        self._pyvirtualcam = pyvirtualcam
        self.backend = backend or None
        self.device = device or None
        self.mode = mode
        self.set_color(color)
        self._cam = None
        self._key = None
        self._rgba_input = None  # True once open on a driver that takes RGBA
        self._bg: Optional[np.ndarray] = None

    def set_color(self, rgb: Sequence[int]) -> None:
        r, g, b = (int(max(0, min(255, c))) for c in list(rgb)[:3])
        self.color_bgr = (b, g, r)
        self.color_rgb01 = (r / 255.0, g / 255.0, b / 255.0)
        self._bg = None

    def gpu_key(self) -> Optional[str]:
        """Which RVM engine output this mode wants, or None for none."""
        if self.mode == "raw" and not self._expects_rgba():
            return None  # OBS raw: the camera frame is sent as-is
        return self.GPU_KEYS.get(self.mode)

    def _expects_rgba(self) -> bool:
        if self._cam is not None:
            return bool(self._rgba_input)
        return self.mode == "alpha" or self.backend in (None, self.ALPHA_BACKEND)

    def _open(self, w: int, h: int, fps: float) -> None:
        pvc = self._pyvirtualcam
        rgba_fmt, bgr_fmt = pvc.PixelFormat.RGBA, pvc.PixelFormat.BGR

        def make(backend, fmt):
            return pvc.Camera(width=w, height=h, fps=fps, fmt=fmt, backend=backend, device=self.device)

        if self.mode == "alpha":
            if self.backend and self.backend != self.ALPHA_BACKEND:
                raise RuntimeError(f"alpha mode needs the Unity Capture driver; backend is set to '{self.backend}'")
            try:
                cam, rgba = make(self.ALPHA_BACKEND, rgba_fmt), True
            except Exception as exc:
                raise RuntimeError(f"alpha mode needs the Unity Capture driver installed ({exc})") from exc
        elif self.backend == self.ALPHA_BACKEND:
            cam, rgba = make(self.ALPHA_BACKEND, rgba_fmt), True
        elif self.backend:
            cam, rgba = make(self.backend, bgr_fmt), False
        else:  # auto: prefer Unity Capture (takes RGBA), else whatever exists
            try:
                cam, rgba = make(self.ALPHA_BACKEND, rgba_fmt), True
            except Exception:
                cam, rgba = make(None, bgr_fmt), False
        self._cam, self._rgba_input = cam, rgba
        log.info("Virtual webcam '%s' (%s) %dx%d@%g %s input", cam.device, cam.backend, w, h, fps,
                 "RGBA" if rgba else "BGR")

    def _ensure(self, w: int, h: int, fps: float) -> None:
        fps = fps if fps and fps > 0 else 30.0
        key = (w, h, fps)
        needs_unity = self.mode == "alpha" and not self._rgba_input
        if self._cam is not None and self._key == key and not needs_unity:
            return
        self.close()
        self._open(w, h, fps)
        self._key = key

    @property
    def device_name(self) -> str:
        return self._cam.device if self._cam is not None else ""

    def _matted_cpu(self, bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if self._bg is None or self._bg.shape[:2] != (h, w):
            self._bg = np.empty((h, w, 3), np.uint8)
            self._bg[:] = self.color_bgr
        wa = alpha.astype(np.float32) * (1.0 / 255.0)
        return cv2.blendLinear(bgr, self._bg, wa, 1.0 - wa)

    def send(self, bgr: np.ndarray, alpha: Optional[np.ndarray], fps: float,
             rgba: Optional[np.ndarray] = None, rgba_key: Optional[str] = None) -> None:
        """``rgba`` is the GPU-built image named ``rgba_key`` (see gpu_key).
        It's ignored if it was prepared for a different mode (the mode can
        change between inference and output); the frame is then built on the
        CPU instead."""
        h, w = bgr.shape[:2]
        self._ensure(w, h, fps)
        if rgba is not None and rgba_key != self.OPAQUE and rgba_key != self.gpu_key():
            rgba = None
        a = alpha if alpha is not None else np.full((h, w), 255, np.uint8)
        if self._rgba_input:
            if rgba is not None:
                out = rgba
            elif self.mode == "alpha":
                out = make_rgba(bgr, a)
            elif self.mode == "matted":
                out = make_rgba(self._matted_cpu(bgr, a), np.full((h, w), 255, np.uint8))
            else:
                out = make_rgba(bgr, np.full((h, w), 255, np.uint8))
        else:  # BGR-only driver (OBS)
            if alpha is None:
                out = bgr  # opaque: matted == raw
            elif self.mode == "matted":
                out = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR) if rgba is not None else self._matted_cpu(bgr, a)
            else:
                out = bgr
        self._cam.send(np.ascontiguousarray(out))

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:  # pragma: no cover
                pass
            self._cam = None
            self._key = None
            self._rgba_input = None
