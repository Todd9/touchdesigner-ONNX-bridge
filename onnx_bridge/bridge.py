"""The bridge: camera -> RVM -> Spout / virtual webcam, plus head tracking,
controlled over OSC.

Threads:
  capture  - owns the camera (see capture.py)
  osc      - receives commands from TouchDesigner
  main     - RVM inference (engine changes are queued here with ``_on_main``)
  outputs  - Spout, virtual webcam and preview. Runs in parallel with
             inference, so frame time is the slower of the two rather than
             their sum. Spout's OpenGL context belongs to this thread, so
             output changes are queued here with ``_on_output``.
  head     - head tracker (see head/tracker.py). Reads the newest camera frame
             on its own, so it never delays the matte, and sends its result to
             TouchDesigner every frame on a separate data port. Its models and
             calibration belong to this thread: changes are queued with
             ``_on_head``.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from . import __version__
from .cameras import COMMON_MODES, FOURCCS, PROPERTY_IDS, list_devices, ref_from_id
from .capture import LIVE, CaptureInfo, CaptureThread
from .config import BridgeConfig, default_model_dir
from .head.tracker import SOURCE_NAMES, HeadResult
from .matting import RVMEngine
from .models import ensure_model
from .outputs import SpoutOutput, VirtualCamOutput, make_rgba

log = logging.getLogger(__name__)


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "yes")
    return bool(v)


def parse_mode(text: str):
    """'1920x1080@60' -> (1920, 1080, 60.0)"""
    size, _, fps = text.partition("@")
    w, _, h = size.lower().partition("x")
    return int(w), int(h), float(fps or 30)


class Bridge:
    def __init__(self, cfg: BridgeConfig, cfg_path: Path, preview: bool = False):
        self.cfg = cfg
        self.preview = preview
        self.cfg_path = cfg_path
        self._main_tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._running = threading.Event()
        self._send_lock = threading.Lock()

        self.engine: Optional[RVMEngine] = None
        self.spout: Optional[SpoutOutput] = None
        self.vcam: Optional[VirtualCamOutput] = None

        self.out_fps = 0.0
        self.latency_ms = 0.0
        self.infer_ms = 0.0  # running average of the matting step (0 when off)
        # Per-stage time totals and counts for the periodic log line.
        self._stages = {k: [0.0, 0] for k in ("infer", "spout", "vcam", "preview")}
        self.outputs = OutputWorker(self)
        self.head = HeadWorker(self)
        # Last frame's matte, for the head tracker's optional matte check
        # (written by the main thread, read by the head thread; a reference swap).
        self.last_alpha: Optional[np.ndarray] = None
        self._last_out = 0.0
        self._heartbeat = 0

        self._osc_client = None
        self._osc_server = None
        self.capture = CaptureThread(cfg.camera, cfg.source_file,
                                     on_status=self._camera_status, on_info=self._camera_info)

    # =====================================================================
    # OSC
    # =====================================================================
    def send(self, address: str, *args) -> None:
        if self._osc_client is None:
            return
        try:
            with self._send_lock:
                self._osc_client.send_message(address, list(args))
        except OSError as exc:  # TouchDesigner not running yet, etc.
            log.debug("OSC send %s failed: %s", address, exc)

    def _start_osc(self) -> None:
        from pythonosc.dispatcher import Dispatcher
        from pythonosc.osc_server import ThreadingOSCUDPServer
        from pythonosc.udp_client import SimpleUDPClient

        o = self.cfg.osc
        self._osc_client = SimpleUDPClient(o.td_host, o.td_port)
        d = Dispatcher()
        routes = {
            "/bridge/ping": self._h_ping,
            "/bridge/devices/refresh": lambda *a: self.send_devices(),
            "/bridge/camera/select": self._h_select,
            "/bridge/camera/backend": self._h_backend,
            "/bridge/camera/mode": self._h_mode,
            "/bridge/camera/fourcc": self._h_fourcc,
            "/bridge/camera/prop": self._h_prop,
            "/bridge/camera/dialog": lambda *a: self.capture.open_settings_dialog(),
            "/bridge/camera/reopen": lambda *a: self.capture.reopen(),
            "/bridge/matting/enable": self._h_matting_enable,
            "/bridge/matting/downsample": self._h_downsample,
            "/bridge/matting/reset": lambda *a: self._on_main(self._reset_engine),
            "/bridge/matting/model": self._h_model,
            "/bridge/spout/enable": self._h_spout_enable,
            "/bridge/spout/name": self._h_spout_name,
            "/bridge/spout/invert": self._h_spout_invert,
            "/bridge/spout/source": self._h_spout_source,
            "/bridge/spout/premultiply": self._h_spout_premult,
            "/bridge/vcam/enable": self._h_vcam_enable,
            "/bridge/vcam/mode": self._h_vcam_mode,
            "/bridge/vcam/color": self._h_vcam_color,
            "/bridge/head/enable": self._h_head_enable,
            "/bridge/head/tilt": lambda v, *a: self._h_head_geo("tilt", float(v)),
            "/bridge/head/height": lambda v, *a: self._h_head_geo("cam_height", float(v)),
            "/bridge/head/hfov": lambda v, *a: self._h_head_geo("hfov", float(v)),
            "/bridge/head/yaw": lambda v, *a: self._h_head_geo("yaw", float(v)),
            "/bridge/head/roll": lambda v, *a: self._h_head_geo("roll", float(v)),
            "/bridge/head/eye_height": lambda v, *a: self._h_head_geo("eye_height", float(v)),
            "/bridge/head/median": self._h_head_median,
            "/bridge/head/fallback": self._h_head_fallback,
            "/bridge/head/matte_check": self._h_head_matte,
            "/bridge/head/calib_distance": self._h_head_calib_distance,
            "/bridge/head/calibrate": self._h_head_calibrate,
            "/bridge/head/calib_clear": lambda *a: self._on_head(self.head.clear_calibration),
            "/bridge/head/reset": lambda *a: self._on_head(self.head.reset_tracking),
            "/bridge/head/data_port": self._h_head_port,
            "/bridge/save": lambda *a: self.save(),
            "/bridge/quit": lambda *a: self.stop(),
        }
        for addr, fn in routes.items():
            d.map(addr, self._guard(fn))
        d.set_default_handler(lambda addr, *a: log.warning("Unknown OSC address %s %s", addr, a))

        self._osc_server = ThreadingOSCUDPServer((o.listen_host, o.listen_port), d)
        threading.Thread(target=self._osc_server.serve_forever, name="osc", daemon=True).start()
        log.info("OSC: listening on %s:%d, sending to %s:%d", o.listen_host, o.listen_port, o.td_host, o.td_port)

    def _guard(self, fn):
        def handler(address, *args):
            log.debug("OSC in %s %s", address, args)
            try:
                fn(*args)
            except Exception as exc:
                log.exception("OSC %s failed", address)
                self.send("/bridge/error", f"{address}: {exc}")
        return handler

    def _on_main(self, fn: Callable[[], None]) -> None:
        self._main_tasks.put(fn)

    def _on_output(self, fn: Callable[[], None]) -> None:
        self.outputs.post(fn)

    def _on_head(self, fn: Callable[[], None]) -> None:
        self.head.post(fn)

    # ---- handlers -------------------------------------------------------
    def _h_ping(self, *args) -> None:
        self.send("/bridge/hello", __version__)
        self.send_full_state()

    def _h_select(self, stable_id, *args) -> None:
        devices = list_devices(self.cfg.camera.backend)
        self.capture.select_device(ref_from_id(str(stable_id), devices))

    def _h_backend(self, name, *args) -> None:
        name = str(name).lower()
        if name not in ("dshow", "msmf"):
            raise ValueError("backend must be dshow or msmf")
        if name == self.cfg.camera.backend:
            return
        self.cfg.camera.backend = name
        self.capture.reopen()
        self.send_devices()

    def _h_mode(self, *args) -> None:
        if len(args) == 1 and isinstance(args[0], str):
            w, h, fps = parse_mode(args[0])
            fourcc = ""
        else:
            w, h, fps = int(args[0]), int(args[1]), float(args[2])
            fourcc = str(args[3]) if len(args) > 3 else ""
        self.capture.set_mode(w, h, fps, fourcc)

    def _h_fourcc(self, fourcc, *args) -> None:
        c = self.cfg.camera
        self.capture.set_mode(c.width, c.height, c.fps, str(fourcc).upper())

    def _h_prop(self, name, value, *args) -> None:
        name = str(name).lower()
        if name not in PROPERTY_IDS:
            raise ValueError(f"unknown property {name}")
        self.capture.set_property(name, float(value))

    def _h_matting_enable(self, value, *args) -> None:
        self.cfg.matting_enabled = _truthy(value)

    def _h_downsample(self, value, *args) -> None:
        ratio = float(value)
        self.cfg.model.downsample_ratio = ratio

        def apply():
            if self.engine:
                self.engine.downsample_ratio = ratio
                self.send_model()
        self._on_main(apply)

    def _h_model(self, variant, precision=None, *args) -> None:
        m = self.cfg.model
        variant = str(variant).lower()
        precision = str(precision).lower() if precision else m.precision
        if (variant, precision) == (m.variant, m.precision) and self.engine is not None:
            return  # TouchDesigner re-sends everything on connect; don't reload
        m.variant, m.precision = variant, precision
        m.model_path = ""  # an explicit path would override the choice
        self._on_main(self._load_engine)

    def _h_spout_enable(self, value, *args) -> None:
        self.cfg.spout.enabled = _truthy(value)
        self._on_output(self._sync_spout)

    def _h_spout_name(self, name, *args) -> None:
        self.cfg.spout.sender_name = str(name)
        self._on_output(self._sync_spout)

    def _h_spout_invert(self, value, *args) -> None:
        self.cfg.spout.invert = _truthy(value)
        self._on_output(self._sync_spout)

    def _h_spout_source(self, value, *args) -> None:
        value = str(value).lower()
        if value not in ("camera", "foreground"):
            raise ValueError("source must be camera or foreground")
        self.cfg.spout.rgb_source = value

    def _h_spout_premult(self, value, *args) -> None:
        self.cfg.spout.premultiply = _truthy(value)

    def _h_vcam_enable(self, value, *args) -> None:
        self.cfg.virtualcam.enabled = _truthy(value)
        self._on_output(self._sync_vcam)

    def _h_vcam_mode(self, value, *args) -> None:
        value = str(value).lower()
        if value not in ("raw", "matted", "alpha"):
            raise ValueError("vcam mode must be raw, matted or alpha")
        self.cfg.virtualcam.mode = value
        self._on_output(self._sync_vcam)

    def _h_vcam_color(self, r, g, b, *args) -> None:
        rgb = [float(r), float(g), float(b)]
        if max(rgb) <= 1.0:  # TouchDesigner colours are 0..1
            rgb = [c * 255.0 for c in rgb]
        self.cfg.virtualcam.color = [int(round(c)) for c in rgb]
        self._on_output(self._sync_vcam)

    def _h_head_enable(self, value, *args) -> None:
        self.cfg.head.enabled = _truthy(value)
        self._on_head(self.head.sync)

    def _h_head_geo(self, name: str, value: float) -> None:
        if getattr(self.cfg.head, name) == value:
            return
        setattr(self.cfg.head, name, value)
        self._on_head(self.head.sync)

    def _h_head_median(self, value, *args) -> None:
        self.cfg.head.median = max(1, int(float(value)))
        self._on_head(self.head.sync)

    def _h_head_fallback(self, value, *args) -> None:
        self.cfg.head.yolo_fallback = _truthy(value)
        self._on_head(self.head.sync)

    def _h_head_matte(self, value, *args) -> None:
        self.cfg.head.matte_check = _truthy(value)
        self._on_head(self.head.sync)

    def _h_head_calib_distance(self, label, metres, *args) -> None:
        label = str(label).lower()
        if label not in ("near", "mid", "far"):
            raise ValueError("calibration point must be near, mid or far")
        setattr(self.cfg.head, f"calib_{label}", float(metres))

    def _h_head_calibrate(self, label, *args) -> None:
        label = str(label).lower()
        if label not in ("near", "mid", "far"):
            raise ValueError("calibration point must be near, mid or far")
        distance = float(getattr(self.cfg.head, f"calib_{label}"))
        self._on_head(lambda: self.head.calibrate(label, distance))

    def _h_head_port(self, value, *args) -> None:
        self.cfg.head.data_port = int(value)
        self._on_head(self.head.sync)

    # ---- state reports ----------------------------------------------------
    def send_devices(self) -> None:
        devices = list_devices(self.cfg.camera.backend)
        flat: List[str] = []
        for d in devices:
            flat += [d.stable_id, d.label]
        self.send("/bridge/devices", *flat)

    def send_camera(self) -> None:
        info = self.capture.info
        dev = info.device
        self.send("/bridge/camera", dev.stable_id if dev else "", dev.label if dev else "",
                  info.width, info.height, float(info.fps), info.fourcc)
        flat: list = []
        for k, v in info.properties.items():
            flat += [k, float(v)]
        if flat:
            self.send("/bridge/props", *flat)

    def send_model(self) -> None:
        e = self.engine
        self.send("/bridge/model", self.cfg.model.variant, self.cfg.model.precision,
                  e.device if e else "none", ",".join(e.providers) if e else "",
                  float(self.cfg.model.downsample_ratio), e.model_name if e else "")

    def send_full_state(self) -> None:
        self.send("/bridge/modes", *[f"{w}x{h}@{f}" for w, h, f in COMMON_MODES])
        self.send("/bridge/fourccs", *FOURCCS)
        self.send("/bridge/propnames", *PROPERTY_IDS.keys())
        self.send_devices()
        self.send("/bridge/status", self.capture.state, "")
        self.send_camera()
        self.send_model()
        self.send("/bridge/outputs", int(self.spout is not None), self.cfg.spout.sender_name,
                  int(self.vcam is not None), self.vcam.device_name if self.vcam else "")
        self.head.send_state()

    def _camera_status(self, state: str, msg: str) -> None:
        self.send("/bridge/status", state, msg)

    def _camera_info(self, info: CaptureInfo) -> None:
        self.send_camera()

    # =====================================================================
    # Engine and outputs (main thread only)
    # =====================================================================
    def _load_engine(self) -> None:
        m = self.cfg.model
        self.send("/bridge/status", self.capture.state, f"loading model {m.variant} {m.precision}...")
        try:
            model_dir = Path(m.model_dir) if m.model_dir else default_model_dir()
            path = Path(m.model_path) if m.model_path else ensure_model(m.variant, m.precision, model_dir)
            self.engine = RVMEngine(path, m.providers, m.downsample_ratio, trt_cache_dir=model_dir / "trt_cache")
            if self.engine.device == "cpu":
                self.send("/bridge/error", "RVM is running on the CPU: install onnxruntime-gpu and CUDA for real-time speed")
        except Exception as exc:
            log.exception("Could not load RVM model")
            self.send("/bridge/error", f"model load failed: {exc}")
        self.send_model()

    def _reset_engine(self) -> None:
        if self.engine:
            self.engine.reset()

    def _sync_spout(self) -> None:
        s = self.cfg.spout
        if not s.enabled:
            if self.spout:
                self.spout.close()
                self.spout = None
            return
        try:
            if self.spout is None:
                self.spout = SpoutOutput(s.sender_name, s.invert)
            else:
                self.spout.set_name(s.sender_name)
                self.spout.invert = s.invert
        except Exception as exc:
            # Leave s.enabled alone: it's the user's choice, and saving the
            # config must not turn a one-off failure (e.g. SpoutGL missing
            # at the time) into a permanent "off". It's retried the next time
            # the settings are synced (any Spout change or TD reconnect).
            log.error("Spout unavailable: %s", exc)
            self.send("/bridge/error", f"spout: {exc}")
            self.spout = None

    def _sync_vcam(self) -> None:
        v = self.cfg.virtualcam
        if not v.enabled:
            if self.vcam:
                self.vcam.close()
                self.vcam = None
            return
        try:
            if self.vcam is None:
                self.vcam = VirtualCamOutput(v.backend, v.device, v.mode, v.color)
            else:
                self.vcam.mode = v.mode
                self.vcam.set_color(v.color)
        except Exception as exc:
            log.error("Virtual webcam unavailable: %s", exc)  # v.enabled kept, as for Spout
            self.send("/bridge/error", f"virtual webcam: {exc}")
            self.vcam = None

    # =====================================================================
    # Lifecycle
    # =====================================================================
    def save(self) -> None:
        self.cfg.save(self.cfg_path)
        self.send("/bridge/saved", str(self.cfg_path))

    def stop(self) -> None:
        self._running.clear()

    def run(self) -> None:
        self._running.set()
        self._start_osc()
        self.send("/bridge/hello", __version__)
        self._load_engine()
        if not self.cfg.spout.enabled:
            log.warning("Spout output is off (spout.enabled = false in the config). Turn it on with the "
                        "component's Spout toggle, or start with --spout")
        self.outputs.start()
        self._on_output(self._sync_spout)
        self._on_output(self._sync_vcam)
        self.capture.start()
        self.head.start()
        self.send_full_state()

        last_seq = 0
        next_beat = 0.0
        next_log = time.perf_counter() + 5.0
        try:
            while self._running.is_set():
                self._run_main_tasks()
                seq, frame, t_frame = self.capture.wait_frame(last_seq, timeout=0.1)
                now = time.perf_counter()
                if now >= next_beat:
                    self._beat()
                    next_beat = now + self.cfg.osc.heartbeat_interval
                if now >= next_log:
                    self._log_stats()
                    next_log = now + 5.0
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                self._process(frame, t_frame)
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            self._shutdown()

    def _run_main_tasks(self) -> None:
        while True:
            try:
                fn = self._main_tasks.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as exc:
                log.exception("main-thread task failed")
                self.send("/bridge/error", str(exc))

    def _stage(self, key: str, seconds: float) -> None:
        acc = self._stages[key]
        acc[0] += seconds
        acc[1] += 1

    def _process(self, frame: np.ndarray, t_frame: float) -> None:
        """Main thread: matting only, then hand the frame to the output thread.

        Spout and the alpha virtual webcam each get their own RGBA image built
        on the GPU: Spout's follows the Spout RGB and Premultiply settings,
        and the virtual webcam's matches its mode (raw, matted, or straight
        alpha)."""
        s = self.cfg.spout
        spout_key = vcam_key = None
        if self.spout is not None:
            spout_key = "rgba_{}{}_u8".format("fgr" if s.rgb_source == "foreground" else "cam",
                                              "_pm" if s.premultiply else "")
        if self.vcam is not None:
            vcam_key = self.vcam.gpu_key()
        t0 = time.perf_counter()
        res = {}
        if self.cfg.matting_enabled and self.engine is not None:
            wanted = {"pha_u8"} | {k for k in (spout_key, vcam_key) if k}
            try:
                bg = self.vcam.color_rgb01 if self.vcam is not None else (0.0, 1.0, 0.0)
                res = self.engine.process(frame, outputs=wanted, bg_rgb=bg)
            except Exception as exc:
                log.exception("Inference failed")
                self.send("/bridge/error", f"inference: {exc}")
                self.engine = None
        # alpha None = matting off (or failed): the image is fully opaque, so
        # every output is the same RGBA and is built once on the output thread.
        alpha = res.get("pha_u8")
        self.last_alpha = alpha
        dt = time.perf_counter() - t0
        self._stage("infer", dt)
        self.infer_ms = dt * 1000.0 if self.infer_ms == 0 else self.infer_ms * 0.9 + dt * 100.0
        self.outputs.submit((frame, alpha, res.get(spout_key), res.get(vcam_key), vcam_key, t_frame))

    def _output(self, job) -> None:
        """Output thread: Spout, virtual webcam, preview."""
        frame, alpha, spout_rgba, vcam_rgba, vcam_key, t_frame = job
        t1 = time.perf_counter()  # the shared conversion below counts toward "spout"
        if alpha is None:
            # Matting off: one fast conversion (alpha = 255) serves every
            # output. Premultiplying and compositing change nothing at full
            # opacity, so all modes share it.
            opaque = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            spout_rgba = vcam_rgba = opaque
            vcam_key = VirtualCamOutput.OPAQUE
        if self.spout is not None:
            if spout_rgba is None:  # matting failed for this frame
                spout_rgba = make_rgba(frame, alpha)
            self.spout.send(spout_rgba)
            t2 = time.perf_counter()
            self._stage("spout", t2 - t1)
            t1 = t2
        if self.vcam is not None:
            try:
                self.vcam.send(frame, alpha, self.capture.info.fps, rgba=vcam_rgba, rgba_key=vcam_key)
            except Exception as exc:
                log.exception("Virtual webcam send failed")
                self.send("/bridge/error", f"virtual webcam: {exc}")
                self.vcam.close()
                self.vcam = None
            t2 = time.perf_counter()
            self._stage("vcam", t2 - t1)
            t1 = t2
        if self.preview:
            self._show_preview(frame, alpha)
            self._stage("preview", time.perf_counter() - t1)

        done = time.perf_counter()
        self.latency_ms = (done - t_frame) * 1000.0
        if self._last_out:
            dt = done - self._last_out
            if dt > 0:
                inst = 1.0 / dt
                self.out_fps = inst if self.out_fps == 0 else self.out_fps * 0.9 + inst * 0.1
        self._last_out = done

    def _show_preview(self, frame: np.ndarray, alpha: np.ndarray) -> None:
        """Debug window: camera | alpha | composite over grey. Press q to quit."""
        import cv2

        h, w = frame.shape[:2]
        scale = min(1.0, 640.0 / w)
        size = (int(w * scale), int(h * scale))
        f = cv2.resize(frame, size)
        a = cv2.resize(alpha, size) if alpha is not None else np.full(size[::-1], 255, np.uint8)
        grey = np.full_like(f, 128)
        wa = a.astype(np.float32) / 255.0
        comp = cv2.blendLinear(f, grey, wa, 1.0 - wa)
        r = self.head.result
        if r is not None and r.valid:
            f = f.copy()
            color = (80, 255, 80) if r.source == 1 else (0, 180, 255)
            if r.box is not None:
                b = (r.box * scale).astype(int)
                cv2.rectangle(f, (b[0], b[1]), (b[2], b[3]), color, 1, cv2.LINE_AA)
            cv2.drawMarker(f, (int(r.x * scale), int(r.y * scale)), color, cv2.MARKER_CROSS, 12, 2)
            cv2.putText(f, f"{SOURCE_NAMES[r.source]} z {r.z:.2f}  out {r.wall_out:.2f}  h {r.wall_height:.2f} m",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.imshow("onnx_bridge preview (q to quit)", np.hstack([f, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), comp]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self.stop()

    def _log_stats(self) -> None:
        stages, self._stages = self._stages, {k: [0.0, 0] for k in self._stages}
        if self.capture.state != LIVE:
            return
        parts = [f"{'matting' if k == 'infer' else k} {tot * 1000.0 / n:.1f}"
                 for k, (tot, n) in stages.items() if n]
        dropped, self.outputs.dropped = self.outputs.dropped, 0
        head = self.head.stats_text()
        log.info("camera %.1f fps | output %.1f fps | latency %.1f ms | avg ms: %s%s%s",
                 self.capture.measured_fps, self.out_fps, self.latency_ms, ", ".join(parts),
                 f" | output busy, skipped {dropped}" if dropped else "", f" | {head}" if head else "")

    def _beat(self) -> None:
        self._heartbeat += 1
        self.send("/bridge/heartbeat", self._heartbeat)
        live = self.capture.state == LIVE
        self.send("/bridge/stats",
                  float(self.capture.measured_fps if live else 0.0),
                  float(self.out_fps if live else 0.0),
                  float(self.infer_ms if live else 0.0),
                  float(self.latency_ms))
        self.send("/bridge/head/stats", float(self.head.fps if live else 0.0), float(self.head.ms))

    def _shutdown(self) -> None:
        log.info("Shutting down")
        self.head.stop()
        self.head.join(timeout=3)
        self.capture.stop()
        self.capture.join(timeout=3)
        self.outputs.stop()
        self.outputs.join(timeout=3)
        self.send("/bridge/status", "stopped", "bridge exited")
        if self._osc_server:
            self._osc_server.shutdown()


class OutputWorker(threading.Thread):
    """Runs the outputs on their own thread. Holds at most one pending frame:
    if outputs fall behind, the older frame is replaced by the newest one,
    so latency can't build up."""

    def __init__(self, bridge: "Bridge"):
        super().__init__(name="outputs", daemon=True)
        self.bridge = bridge
        self._tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._cond = threading.Condition()
        self._job = None
        self._stop_flag = False
        self.dropped = 0

    def submit(self, job) -> None:
        with self._cond:
            if self._job is not None:
                self.dropped += 1
            self._job = job
            self._cond.notify()

    def post(self, fn: Callable[[], None]) -> None:
        self._tasks.put(fn)
        with self._cond:
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify()

    def _run_tasks(self) -> None:
        while True:
            try:
                fn = self._tasks.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as exc:
                log.exception("output task failed")
                self.bridge.send("/bridge/error", str(exc))

    def run(self) -> None:
        b = self.bridge
        while True:
            self._run_tasks()
            with self._cond:
                if self._job is None and not self._stop_flag:
                    self._cond.wait(0.1)
                if self._stop_flag:
                    break
                job, self._job = self._job, None
            if job is None:
                continue
            try:
                b._output(job)
            except Exception as exc:
                log.exception("output failed")
                b.send("/bridge/error", f"output: {exc}")
        # Spout/vcam/preview resources were created on this thread; release here.
        if b.spout:
            b.spout.close()
            b.spout = None
        if b.vcam:
            b.vcam.close()
            b.vcam = None
        if b.preview:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass


class HeadWorker(threading.Thread):
    """Head tracking on its own thread: newest camera frame -> HeadTracker ->
    OSC data to TouchDesigner (``cfg.head.data_port``), one bundle of values
    per frame. Owns the tracker; other threads post closures with ``post``."""

    # OSC name -> HeadResult field. x/y/z are wall coordinates (x along the wall,
    # y height above the floor, z out from the wall); z_camera_axis is depth
    # along the (tilted) camera axis, which is what apparent size measures.
    DATA_FIELDS = (("x", "wall_x"), ("y", "wall_height"), ("z", "wall_out"),
                   ("z_camera_axis", "z"), ("z_camera_axis_raw", "z_raw"),
                   ("u", "u"), ("v", "v"), ("yaw", "yaw"), ("pitch", "pitch"), ("roll", "roll"))

    def __init__(self, bridge: "Bridge"):
        super().__init__(name="head", daemon=True)
        self.bridge = bridge
        self._tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._stop_flag = threading.Event()
        self.tracker = None
        self.result: Optional[HeadResult] = None  # read by the preview
        self.fps = 0.0
        self.ms = 0.0
        self._ms_acc = [0.0, 0]
        self._client = None
        self._client_port = 0
        self._last_t = 0.0
        self._state = ("off", "")
        self._sent_eye_height = None

    # ---- control (any thread) ------------------------------------------
    def post(self, fn: Callable[[], None]) -> None:
        self._tasks.put(fn)

    def stop(self) -> None:
        self._stop_flag.set()

    def stats_text(self) -> str:
        acc, self._ms_acc = self._ms_acc, [0.0, 0]
        if not acc[1]:
            return ""
        models = self.tracker.timing_text() if self.tracker is not None else ""
        return f"head {self.fps:.1f} fps {acc[0] / acc[1]:.1f} ms" + (f" ({models})" if models else "")

    def send_state(self) -> None:
        self.bridge.send("/bridge/head/status", *self._state)
        if self.tracker is not None:
            self._send_calib()

    def _send_calib(self) -> None:
        t = self.tracker
        self.bridge.send("/bridge/head/calib", t.describe_calibration())
        m = t.mounting
        # measured angles for TD's "Use Measured Angles" (nothing = not measured)
        if m is not None:
            self.bridge.send("/bridge/head/angles", float(m.tilt), float(m.yaw), float(m.roll), float(m.residual_deg))
        else:
            self.bridge.send("/bridge/head/angles")
        v = t.calib.geometry.get("verify")
        self.bridge.send("/bridge/head/verify", v["text"] if v else "")

    def _status(self, state: str, message: str = "") -> None:
        self._state = (state, message)
        self.bridge.send("/bridge/head/status", state, message)

    # ---- head thread only ----------------------------------------------
    def _calib_path(self) -> Path:
        h = self.bridge.cfg.head
        return Path(h.calib_file) if h.calib_file else self.bridge.cfg_path.parent / "head_calibration.json"

    def _load(self) -> None:
        from .head.tracker import Geometry, HeadTracker

        b = self.bridge
        h = b.cfg.head
        model_dir = Path(b.cfg.model.model_dir) if b.cfg.model.model_dir else default_model_dir()
        self._status("loading", "loading head models...")
        try:
            self.tracker = HeadTracker(model_dir, self._calib_path(), fuse=h.fuse, yolo_fallback=True,
                                       median=h.median, matte_check=h.matte_check, providers=h.providers,
                                       geometry=Geometry(hfov=h.hfov, tilt=h.tilt, cam_height=h.cam_height))
        except Exception as exc:
            log.exception("Could not load the head tracker")
            self._status("error", f"head models: {exc}")
            b.send("/bridge/error", f"head tracking: {exc}")
            h.enabled = False
            return
        for note in self.tracker.notes:
            b.send("/bridge/error", f"head tracking: {note}")
        self.sync()
        self.send_state()

    def sync(self) -> None:
        """Apply cfg.head to the tracker (idempotent; TD re-sends everything on connect)."""
        h = self.bridge.cfg.head
        if h.enabled and self.tracker is None:
            self._load()
            return
        if self.tracker is not None:
            t = self.tracker
            solve_inputs = (t.geo.cam_height, t.geo.hfov)
            t.geo.tilt, t.geo.cam_height, t.geo.hfov = h.tilt, h.cam_height, h.hfov
            t.geo.yaw, t.geo.roll = h.yaw, h.roll
            if (h.cam_height, h.hfov) != solve_inputs:
                t.geometry_changed()  # both enter the mounting solve
            t.set_eye_height(h.eye_height)  # no-op unless changed (or first sync)
            if (h.cam_height, h.hfov) != solve_inputs or h.eye_height != self._sent_eye_height:
                self._sent_eye_height = h.eye_height
                self.send_state()
            if t.out.median != h.median:
                t.out.set_median(h.median)
            t.out.fallback = h.yolo_fallback
            t.out.matte_check = h.matte_check
        self._status("running" if h.enabled and self.tracker else "off",
                     "" if h.enabled else "head tracking disabled")
        if not h.enabled:
            self._send_data(HeadResult())

    def calibrate(self, label: str, distance: float) -> None:
        if self.tracker is None:
            raise RuntimeError("head tracking is not running")
        b = self.bridge
        if label == "mid":  # the mid point checks the calibration, it doesn't change it
            self.tracker.verify(distance)
            self._send_calib()
            return
        done, warnings = self.tracker.calibrate(label, distance)
        if not done:
            b.send("/bridge/error", f"head calibration {label}: no face seen in the last couple of seconds")
        for w in warnings:
            b.send("/bridge/error", f"head calibration: {w}")
        self._send_calib()

    def clear_calibration(self) -> None:
        if self.tracker is not None:
            self.tracker.clear_calibration()
            self._send_calib()

    def reset_tracking(self) -> None:
        if self.tracker is not None:
            self.tracker.reset_tracking()

    def _send_data(self, r: HeadResult) -> None:
        b = self.bridge
        port = b.cfg.head.data_port
        if self._client is None or self._client_port != port:
            from pythonosc.udp_client import SimpleUDPClient
            self._client = SimpleUDPClient(b.cfg.osc.td_host, port)
            self._client_port = port
        try:
            self._client.send_message("/head/valid", int(r.valid))
            self._client.send_message("/head/source", int(r.source))
            if r.valid:
                self._client.send_message("/head/models", int(r.models))
                for name, f in self.DATA_FIELDS:
                    v = getattr(r, f)
                    if v == v:  # not NaN (pose is missing during the YOLO fallback)
                        self._client.send_message(f"/head/{name}", float(v))
        except OSError as exc:
            log.debug("head data send failed: %s", exc)

    def _run_tasks(self) -> None:
        while True:
            try:
                fn = self._tasks.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as exc:
                log.exception("head task failed")
                self.bridge.send("/bridge/error", f"head: {exc}")

    def run(self) -> None:
        b = self.bridge
        self.sync()
        last_seq = 0
        while not self._stop_flag.is_set():
            self._run_tasks()
            if self.tracker is None or not b.cfg.head.enabled:
                self._stop_flag.wait(0.1)
                continue
            seq, frame, _ = b.capture.wait_frame(last_seq, timeout=0.1)
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            alpha = b.last_alpha if b.cfg.head.matte_check else None
            try:
                r = self.tracker.process(frame, alpha)
            except Exception as exc:
                log.exception("head tracking failed")
                b.send("/bridge/error", f"head tracking: {exc}")
                self._stop_flag.wait(1.0)
                continue
            self.result = r
            self._send_data(r)  # valid/source every frame, so a lost UDP packet can't leave TD stale
            now = time.perf_counter()
            if self._last_t:
                inst = 1.0 / max(now - self._last_t, 1e-6)
                self.fps = inst if self.fps == 0 else self.fps * 0.9 + inst * 0.1
            self._last_t = now
            self.ms = r.ms if self.ms == 0 else self.ms * 0.9 + r.ms * 0.1
            self._ms_acc[0] += r.ms
            self._ms_acc[1] += 1
