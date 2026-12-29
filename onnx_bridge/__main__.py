"""Command-line entry point: ``python -m onnx_bridge`` (the bridge). The head
distance test bench is ``python -m onnx_bridge.headtest``."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Must be set before OpenCV loads: makes the Media Foundation backend open
# cameras in about a second instead of ~30 s on many Windows machines.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")


def main(argv=None) -> int:
    from . import __version__
    from .config import BridgeConfig, CameraRef, default_config_path

    ap = argparse.ArgumentParser(prog="onnx_bridge", description="Webcam -> RVM matting (Spout) + head tracking (OSC) for TouchDesigner")
    ap.add_argument("--config", type=Path, default=default_config_path(), help="config JSON (default: %(default)s)")
    ap.add_argument("--list-cameras", action="store_true", help="print cameras and their stable IDs, then exit")
    ap.add_argument("--backend", choices=["dshow", "msmf"], help="OpenCV camera backend")
    ap.add_argument("--camera", help="camera to use: stable ID from --list-cameras, or a camera name")
    ap.add_argument("--mode", help="capture mode, e.g. 1920x1080@60")
    ap.add_argument("--fourcc", help="pixel format: YUY2, NV12 or MJPG")
    ap.add_argument("--source", help="use a looping video file instead of a camera (for testing)")
    ap.add_argument("--model", choices=["mobilenetv3", "resnet50"])
    ap.add_argument("--precision", choices=["fp16", "fp32"])
    ap.add_argument("--downsample", type=float, help="RVM downsample_ratio (0.25 suits 1080p portrait)")
    ap.add_argument("--spout-name", help="Spout sender name")
    ap.add_argument("--no-spout", action="store_true", help="disable the Spout output")
    ap.add_argument("--spout", action="store_true", help="enable the Spout output (if the config has it off)")
    ap.add_argument("--vcam", action="store_true", help="enable the virtual webcam output")
    ap.add_argument("--vcam-mode", choices=["raw", "matted", "alpha"],
                    help="alpha needs the Unity Capture driver")
    ap.add_argument("--osc-port", type=int, help="port the bridge listens on")
    ap.add_argument("--td-port", type=int, help="port TouchDesigner listens on")
    ap.add_argument("--no-head", action="store_true", help="disable head tracking")
    ap.add_argument("--tilt", type=float, help="camera tilt down from level, degrees (head wall coordinates)")
    ap.add_argument("--cam-height", type=float, help="lens height above the floor, metres")
    ap.add_argument("--yaw", type=float, help="camera pan, degrees (positive = toward the camera's right)")
    ap.add_argument("--roll", type=float, help="camera roll, degrees (positive = right side up)")
    ap.add_argument("--hfov", type=float, help="camera horizontal field of view, degrees")
    ap.add_argument("--head-port", type=int, help="port TouchDesigner receives head data on (default 7402)")
    ap.add_argument("--preview", action="store_true", help="show a debug window (camera with head marker | alpha | composite)")
    ap.add_argument("--save", action="store_true", help="write the merged settings back to the config file")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = ap.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    from .cameras import list_devices, ref_from_id
    from .bridge import Bridge, parse_mode

    cfg = BridgeConfig.load(args.config)
    if args.backend:
        cfg.camera.backend = args.backend

    if args.list_cameras:
        devices = list_devices(cfg.camera.backend)
        if not devices:
            print("No cameras found.")
        for d in devices:
            print(f"[{d.index}] {d.label}\n    id: {d.stable_id}")
        return 0

    if args.camera:
        devices = list_devices(cfg.camera.backend)
        if any(d.stable_id == args.camera for d in devices) or args.camera.startswith("\\\\?\\"):
            cfg.camera.ref = ref_from_id(args.camera, devices)
        else:  # treat it as a camera name
            cfg.camera.ref = CameraRef(name=args.camera)
    if args.mode:
        cfg.camera.width, cfg.camera.height, cfg.camera.fps = parse_mode(args.mode)
    if args.fourcc:
        cfg.camera.fourcc = args.fourcc.upper()
    if args.source:
        cfg.source_file = args.source
    if args.model:
        cfg.model.variant = args.model
    if args.precision:
        cfg.model.precision = args.precision
    if args.downsample:
        cfg.model.downsample_ratio = args.downsample
    if args.spout_name:
        cfg.spout.sender_name = args.spout_name
    if args.spout:
        cfg.spout.enabled = True
    if args.no_spout:
        cfg.spout.enabled = False
    if args.vcam:
        cfg.virtualcam.enabled = True
    if args.vcam_mode:
        cfg.virtualcam.mode = args.vcam_mode
    if args.osc_port:
        cfg.osc.listen_port = args.osc_port
    if args.td_port:
        cfg.osc.td_port = args.td_port
    if args.no_head:
        cfg.head.enabled = False
    if args.tilt is not None:
        cfg.head.tilt = args.tilt
    if args.cam_height is not None:
        cfg.head.cam_height = args.cam_height
    if args.yaw is not None:
        cfg.head.yaw = args.yaw
    if args.roll is not None:
        cfg.head.roll = args.roll
    if args.hfov is not None:
        cfg.head.hfov = args.hfov
    if args.head_port:
        cfg.head.data_port = args.head_port
    if args.save:
        cfg.save(args.config)

    logging.getLogger(__name__).info("onnx_bridge %s, config %s", __version__, args.config)
    Bridge(cfg, args.config, preview=args.preview).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
