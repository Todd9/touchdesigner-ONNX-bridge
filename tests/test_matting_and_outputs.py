"""Matting tests download the small MobileNetV3 fp32 model (~15 MB) once into
RVM_TEST_MODEL_DIR (default: ./.test_models). Set RVM_SKIP_MODEL_TESTS=1 to skip."""
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from onnx_bridge.config import BridgeConfig
from onnx_bridge.outputs import VirtualCamOutput, make_rgba

MODEL_DIR = Path(os.environ.get("RVM_TEST_MODEL_DIR", Path(__file__).parent.parent / ".test_models"))


@pytest.fixture(scope="module")
def model_path():
    if os.environ.get("RVM_SKIP_MODEL_TESTS"):
        pytest.skip("model tests disabled")
    from onnx_bridge.models import ensure_model

    return ensure_model("mobilenetv3", "fp32", MODEL_DIR)


def _scene(w=640, h=360):
    img = np.full((h, w, 3), (60, 70, 80), np.uint8)
    cv2.ellipse(img, (w // 2, h * 2 // 3), (70, 140), 0, 0, 360, (150, 170, 210), -1)
    cv2.circle(img, (w // 2, h // 4), 45, (140, 160, 200), -1)
    return img


def test_wrapped_model_matches_original(model_path):
    import onnxruntime as ort

    from onnx_bridge.matting import RVMEngine

    img = _scene()
    engine = RVMEngine(model_path, ["CPUExecutionProvider"], 0.25)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    src = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
    all_out = ("pha_u8", "fgr_bgr_u8", "rgba_cam_u8", "rgba_fgr_u8", "rgba_cam_pm_u8", "rgba_fgr_pm_u8")
    for _ in range(3):  # recurrent state must evolve identically
        fgr, pha, *rec = sess.run(None, {"src": src, "r1i": rec[0], "r2i": rec[1], "r3i": rec[2],
                                         "r4i": rec[3], "downsample_ratio": np.array([0.25], np.float32)})
        out = engine.process(img, outputs=all_out)
    alpha, fg = out["pha_u8"], out["fgr_bgr_u8"]
    ref_a = np.clip(pha[0, 0] * 255 + 0.5, 0, 255).astype(np.uint8)
    ref_f = np.clip(fgr[0].transpose(1, 2, 0)[:, :, ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
    assert alpha.shape == img.shape[:2] and alpha.dtype == np.uint8
    assert np.abs(alpha.astype(int) - ref_a).max() <= 1
    assert np.abs(fg.astype(int) - ref_f).max() <= 1

    # straight RGBA = colour (RGB order) + alpha
    rgba = out["rgba_cam_u8"]
    assert rgba.shape == img.shape[:2] + (4,)
    assert np.array_equal(rgba[:, :, :3], img[:, :, ::-1]) and np.array_equal(rgba[:, :, 3], alpha)
    assert np.array_equal(out["rgba_fgr_u8"][:, :, :3], fg[:, :, ::-1])

    # premultiplied RGBA = colour * alpha (within rounding), same alpha
    a = pha[0, 0][..., None]
    for key, colour in (("rgba_cam_pm_u8", img[:, :, ::-1] / 255.0),
                        ("rgba_fgr_pm_u8", fgr[0].transpose(1, 2, 0))):
        pm = out[key]
        ref = np.clip(colour * a * 255 + 0.5, 0, 255)
        assert np.abs(pm[:, :, :3].astype(float) - ref).max() <= 1.0
        assert np.array_equal(pm[:, :, 3], alpha)

    # raw = opaque camera; matted = bg + (camera - bg) * alpha, opaque
    out = engine.process(img, outputs=("pha_u8", "rgba_raw_u8", "rgba_matted_u8"), bg_rgb=(0.0, 0.0, 1.0))
    assert np.array_equal(out["rgba_raw_u8"][:, :, :3], img[:, :, ::-1])
    assert (out["rgba_raw_u8"][:, :, 3] == 255).all() and (out["rgba_matted_u8"][:, :, 3] == 255).all()
    cam = img[:, :, ::-1] / 255.0
    bg = np.array([0.0, 0.0, 1.0])
    # alpha from the model (unrounded) isn't exposed, so allow quantisation error
    ref = (bg + (cam - bg) * (out["pha_u8"][..., None] / 255.0)) * 255
    assert np.abs(out["rgba_matted_u8"][:, :, :3].astype(float) - ref).max() <= 2.0


def test_engine_handles_resolution_and_ratio_changes(model_path):
    from onnx_bridge.matting import RVMEngine

    engine = RVMEngine(model_path, ["CPUExecutionProvider"], 0.25)
    engine.process(_scene(640, 360))
    out = engine.process(_scene(320, 240))
    assert out["pha_u8"].shape == (240, 320) and set(out) == {"pha_u8"}
    engine.downsample_ratio = 0.5
    out = engine.process(_scene(320, 240), outputs=("pha_u8", "rgba_fgr_pm_u8"))
    assert out["rgba_fgr_pm_u8"].shape == (240, 320, 4)
    assert np.array_equal(out["rgba_fgr_pm_u8"][:, :, 3], out["pha_u8"])


def test_make_rgba():
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[:] = (10, 20, 200)  # B, G, R
    alpha = np.array([[0, 255], [128, 64]], np.uint8)
    out = make_rgba(bgr, alpha)
    assert out.shape == (2, 2, 4)
    assert tuple(out[0, 1]) == (200, 20, 10, 255)  # R, G, B, A
    assert out[1, 0, 3] == 128
    pm = make_rgba(bgr, alpha, premultiply=True)
    assert tuple(pm[0, 0, :3]) == (0, 0, 0)
    assert tuple(pm[0, 1, :3]) == (200, 20, 10)


def _fake_pyvirtualcam(monkeypatch, available=("unitycapture", "obs")):
    log = {"opened": [], "sent": []}

    class FakeCam:
        def __init__(self, width, height, fps, fmt, backend, device):
            backend = backend or available[-1]
            if backend not in available:
                raise RuntimeError(f"{backend} not installed")
            if backend == "obs" and fmt == "RGBA":
                raise RuntimeError("Unsupported image format.")
            self.device, self.backend = "fake", backend
            log["opened"].append((fmt, backend))

        def send(self, frame):
            log["sent"].append(frame.copy())

        def close(self):
            pass

    fake = types.SimpleNamespace(Camera=FakeCam, PixelFormat=types.SimpleNamespace(BGR="BGR", RGBA="RGBA"))
    monkeypatch.setitem(sys.modules, "pyvirtualcam", fake)
    return log


def _vc_inputs():
    frame = np.full((4, 4, 3), 200, np.uint8)
    frame[..., 0] = 50  # B=50, G=200, R=200
    alpha = np.zeros((4, 4), np.uint8)
    alpha[:, 2:] = 255
    return frame, alpha


def test_virtualcam_unity_capture_modes(monkeypatch):
    log = _fake_pyvirtualcam(monkeypatch)
    frame, alpha = _vc_inputs()
    vc = VirtualCamOutput(mode="matted", color=(0, 255, 0))
    assert vc.gpu_key() == "rgba_matted_u8"  # auto backend prefers Unity Capture (RGBA)

    vc.send(frame, alpha, 60)  # no GPU image: CPU fallback
    assert log["opened"] == [("RGBA", "unitycapture")]
    out = log["sent"][-1]
    assert tuple(out[0, 0]) == (0, 255, 0, 255)  # background colour, opaque
    assert tuple(out[0, 3]) == (200, 200, 50, 255)  # person, RGB order

    gpu = np.full((4, 4, 4), 7, np.uint8)
    vc.send(frame, alpha, 60, rgba=gpu, rgba_key="rgba_matted_u8")
    assert np.array_equal(log["sent"][-1], gpu)  # GPU image passed straight through
    vc.send(frame, alpha, 60, rgba=gpu, rgba_key="rgba_cam_u8")  # stale key: ignored
    assert not np.array_equal(log["sent"][-1], gpu)

    vc.mode = "raw"
    assert vc.gpu_key() == "rgba_raw_u8"
    vc.send(frame, alpha, 60)
    assert np.array_equal(log["sent"][-1][:, :, :3], frame[:, :, ::-1])
    assert (log["sent"][-1][:, :, 3] == 255).all()

    vc.mode = "alpha"
    vc.send(frame, alpha, 60)
    assert np.array_equal(log["sent"][-1][:, :, 3], alpha)
    assert len(log["opened"]) == 1  # same driver and format: never reopened


def test_virtualcam_obs_fallback(monkeypatch):
    log = _fake_pyvirtualcam(monkeypatch, available=("obs",))
    frame, alpha = _vc_inputs()
    vc = VirtualCamOutput(mode="raw")
    vc.send(frame, alpha, 60)
    assert log["opened"] == [("BGR", "obs")]  # Unity Capture missing -> OBS, 3-channel
    assert vc.gpu_key() is None and np.array_equal(log["sent"][-1], frame)

    vc.mode = "matted"
    gpu = np.zeros((4, 4, 4), np.uint8)
    gpu[..., 0] = 255  # pure red RGBA
    vc.send(frame, alpha, 60, rgba=gpu, rgba_key="rgba_matted_u8")
    assert tuple(log["sent"][-1][0, 0]) == (0, 0, 255)  # converted to BGR

    vc.mode = "alpha"
    with pytest.raises(RuntimeError, match="Unity Capture"):
        vc.send(frame, alpha, 60)
    obs = VirtualCamOutput(backend="obs", mode="alpha")
    with pytest.raises(RuntimeError, match="Unity Capture"):
        obs.send(frame, alpha, 60)


def test_config_roundtrip(tmp_path):
    cfg = BridgeConfig()
    cfg.camera.ref.name = "YoloCam S3"
    cfg.camera.ref.vid = 0x31B2
    cfg.camera.properties = {"exposure": -6.0}
    cfg.virtualcam.mode = "matted"
    p = tmp_path / "c.json"
    cfg.save(p)
    back = BridgeConfig.load(p)
    assert back == cfg


def test_config_ignores_unknown_and_partial(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"camera": {"width": 1280, "bogus": 1}, "extra": true}')
    cfg = BridgeConfig.load(p)
    assert cfg.camera.width == 1280 and cfg.camera.height == 1080
