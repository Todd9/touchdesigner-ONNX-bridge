"""python -m onnx_bridge.headtest  (see README "Head distance test")."""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

SERIES_HELP = """series (comma separated, optional :metric suffix to pick the live size metric):
  yolo_n, yolo_n_crop     YOLOv8n head boxes, full frame / crop around last box
  yolo_m, yolo_m_crop     YOLOv8m head boxes
  scrfd, scrfd_crop       SCRFD-0.5GF face boxes + 5 keypoints
  scrfd10g, scrfd10g_crop SCRFD-10GF (bigger, one-time 290 MB download)
  tddfa                   3DDFA_V2 scale, tracking its own crop (seeded by scrfd_crop)
  tddfa_box               3DDFA_V2 scale, cropped from the scrfd_crop box every frame
  fused                   geometric mean of other series' distances (--fuse, default scrfd,scrfd_crop,tddfa)
  fused_med               running median of fused over --median frames (default 5)
metrics: YOLO w|h|wh, SCRFD w|h|wh|iod|kps, 3DDFA scale. All are logged to the CSV
regardless; the suffix only picks what the live plot shows. e.g. scrfd_crop:iod
"""

DEFAULT_SERIES = "yolo_n,scrfd,scrfd_crop,tddfa,fused,fused_med"


def parse_mode(text: str):
    m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*(?:@\s*([\d.]+))?\s*", text)
    if not m:
        raise argparse.ArgumentTypeError(f"bad mode {text!r}, expected e.g. 1920x1080@60")
    return int(m.group(1)), int(m.group(2)), float(m.group(3) or 30)


def build_series(spec: str, model_dir: Path, providers, args):
    from ..models import ensure
    from ..head.detectors import Scrfd, Tddfa, YoloHead
    from ..head.series import DetectorSeries, FusedSeries, MedianSeries, TddfaSeries

    items = [s.strip() for s in spec.split(",") if s.strip()]
    names = [i.split(":")[0] for i in items]
    fuse = [f.strip() for f in args.fuse.split(",") if f.strip()]
    if "fused_med" in names and "fused" not in names:
        items.insert(names.index("fused_med"), "fused")
        names = [i.split(":")[0] for i in items]
    if "fused" in names:
        # sources must run before the fused series
        items = [i for i in items if i.split(":")[0] not in ("fused", "fused_med")]
        for f in fuse:
            if f not in [i.split(":")[0] for i in items]:
                items.append(f)
        items.append("fused")
        if "fused_med" in names:
            items.append("fused_med")
        names = [i.split(":")[0] for i in items]
    if any(n.startswith("tddfa") for n in names) and "scrfd_crop" not in names:
        items.insert(0, "scrfd_crop")  # 3DDFA needs a face box to start from
    cache = {}

    def det(key):
        if key not in cache:
            if key == "yolo_n":
                cache[key] = YoloHead(ensure("yolo_head_nano.onnx", model_dir), providers, conf=args.conf)
            elif key == "yolo_m":
                cache[key] = YoloHead(ensure("yolo_head_medium.onnx", model_dir), providers, conf=args.conf)
            elif key == "scrfd":
                cache[key] = Scrfd(ensure("scrfd_500m.onnx", model_dir), providers, size=args.scrfd_size)
            elif key == "scrfd10g":
                cache[key] = Scrfd(ensure("scrfd_10g.onnx", model_dir), providers, size=args.scrfd_size)
            elif key == "tddfa":
                cache[key] = Tddfa(ensure("tddfa_mb1_120.onnx", model_dir),
                                   ensure("tddfa_param_mean_std.npz", model_dir), providers)
        return cache[key]

    if args.yolo_anchor == "auto":
        present = [i.split(":")[0] for i in items]
        anchor = next((f for f in ("scrfd_crop", "scrfd", "scrfd10g_crop", "scrfd10g") if f in present), None)
    else:
        anchor = None if args.yolo_anchor == "none" else args.yolo_anchor
    out = []
    for item in items:
        name, _, metric = item.partition(":")
        base, crop = (name[:-5], True) if name.endswith("_crop") else (name, False)
        if base in ("yolo_n", "yolo_m"):
            out.append(DetectorSeries(name, det(base), crop, metric or "w", args.crop_mult, anchor=anchor))
        elif base in ("scrfd", "scrfd10g"):
            out.append(DetectorSeries(name, det(base), crop, metric or "w", args.crop_mult))
        elif name == "fused":
            out.append(FusedSeries("fused", fuse))
        elif name == "fused_med":
            out.append(MedianSeries("fused_med", "fused", args.median))
        elif name in ("tddfa", "tddfa_box"):
            out.append(TddfaSeries(name, det("tddfa"), "scrfd_crop", "box" if name == "tddfa_box" else "track",
                                   metric or "scale"))
        else:
            raise SystemExit(f"unknown series {name!r}\n\n{SERIES_HELP}")
    return out


def main(argv=None) -> int:
    from ..config import CameraConfig, CameraRef, default_model_dir

    ap = argparse.ArgumentParser(prog="python -m onnx_bridge.headtest",
                                 description="Compare head/face models for estimating distance from a webcam.",
                                 epilog=SERIES_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("input")
    src.add_argument("--source", help="video file to analyse (every frame, as fast as possible)")
    src.add_argument("--camera", help="camera name or stable ID (see --list-cameras); default: first camera")
    src.add_argument("--list-cameras", action="store_true")
    src.add_argument("--backend", choices=["dshow", "msmf"], default="dshow")
    src.add_argument("--mode", type=parse_mode, default=(1920, 1080, 60.0), help="e.g. 1920x1080@60")
    src.add_argument("--fourcc", default="YUY2", help="YUY2, NV12 or MJPG")
    mdl = ap.add_argument_group("models")
    mdl.add_argument("--series", default=DEFAULT_SERIES, help=f"what to run (default: {DEFAULT_SERIES})")
    mdl.add_argument("--models", type=Path, default=default_model_dir(), help="model folder (default: %(default)s)")
    mdl.add_argument("--cpu", action="store_true", help="run on the CPU instead of CUDA")
    mdl.add_argument("--conf", type=float, default=0.35, help="YOLO score threshold")
    mdl.add_argument("--scrfd-size", type=int, default=640, help="SCRFD input size (default 640)")
    mdl.add_argument("--fuse", default="scrfd,scrfd_crop,tddfa", help="series averaged by 'fused' (default %(default)s)")
    mdl.add_argument("--median", type=int, default=5, help="frames in fused_med's running median (default 5)")
    mdl.add_argument("--yolo-anchor", default="auto",
                     help="face series that picks YOLO's head box (auto = first SCRFD series, or none)")
    mdl.add_argument("--crop-mult", type=float, default=3.0, help="crop side = this x the last box (default 3)")
    out = ap.add_argument_group("distance and output")
    out.add_argument("--hfov", type=float, default=78.0, help="camera horizontal FOV, degrees (until calibrated)")
    out.add_argument("--calib-near", type=float, default=0.9, help="metres, N key (default 0.9 = about 3 ft)")
    out.add_argument("--calib-distance", type=float, default=1.5, help="metres, C key (default 1.5)")
    out.add_argument("--calib-far", type=float, default=2.4, help="metres, F key (default 2.4 = about 8 ft)")
    out.add_argument("--tilt", type=float, default=15.0, help="camera tilt down, degrees (default 15; [ ] keys adjust)")
    out.add_argument("--cam-height", type=float, default=2.13, help="lens height above the floor, metres (default 2.13 = 7 ft)")
    out.add_argument("--calib-file", type=Path, help="calibration JSON (default: next to the model folder)")
    out.add_argument("--csv", type=Path, help="CSV log path (default: headtest_runs/<time>_<source>.csv)")
    out.add_argument("--no-csv", action="store_true")
    out.add_argument("--osc", default="127.0.0.1:7402", help="TouchDesigner OSC target host:port")
    out.add_argument("--no-osc", action="store_true")
    out.add_argument("--no-preview", action="store_true")
    out.add_argument("--stats-window", type=int, default=60, help="frames used for the live noise numbers")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = ap.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    from ..cameras import list_devices, ref_from_id
    from .app import HeadTest

    if args.list_cameras:
        for d in list_devices(args.backend):
            print(f"[{d.index}] {d.label}\n    id: {d.stable_id}")
        return 0

    providers = ["CPUExecutionProvider"] if args.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    series = build_series(args.series, args.models, providers, args)

    cam = None
    if not args.source:
        cam = CameraConfig(backend=args.backend, fourcc=args.fourcc.upper())
        cam.width, cam.height, cam.fps = args.mode
        if args.camera:
            devices = list_devices(args.backend)
            if any(d.stable_id == args.camera for d in devices) or args.camera.startswith("\\\\?\\"):
                cam.ref = ref_from_id(args.camera, devices)
            else:
                cam.ref = CameraRef(name=args.camera)

    csv_path = None
    if not args.no_csv:
        tag = Path(args.source).stem if args.source else "camera"
        csv_path = args.csv or Path("headtest_runs") / f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}.csv"
    host, _, port = args.osc.rpartition(":")
    HeadTest(series, camera=cam, source=args.source or "", hfov=args.hfov,
             calib_path=args.calib_file or args.models.parent / "headtest_calibration.json",
             calib_distance=args.calib_distance, calib_near=args.calib_near, calib_far=args.calib_far,
             tilt=args.tilt, cam_height=args.cam_height, csv_path=csv_path,
             osc_target=None if args.no_osc else (host or "127.0.0.1", int(port)),
             preview=not args.no_preview, stats_window=args.stats_window).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
