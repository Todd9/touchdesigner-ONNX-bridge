"""One-time export of the head-test models that only ship as PyTorch weights.

    pip install ultralytics          # brings PyTorch (the CPU build is fine)
    python tools/export_models.py

Writes to the head test's model folder (%LOCALAPPDATA%\\onnx_bridge\\models):

  yolo_head_nano.onnx, yolo_head_medium.onnx
      YOLOv8 head detectors trained on SCUT-HEAD, from
      https://github.com/Abcfsa/YOLOv8_head_detector (that repo has no licence
      file, which is why its weights are converted on your machine instead of
      being redistributed here).
  tddfa_mb1_120.onnx, tddfa_param_mean_std.npz
      3DDFA_V2 MobileNet-V1 regressor + its parameter normalisation, from
      https://github.com/cleardusk/3DDFA_V2 (MIT).

The source repos are shallow-cloned with git into a temp folder. Use
--yolo-src / --tddfa-src to point at existing clones instead.

Safety: .pt/.pth files are Python pickles, which can run code when loaded.
Both are loaded with torch.load(weights_only=True) against an allow-list of
known model classes (ULTRALYTICS_SAFE_LOAD for the YOLO checkpoints), so a
tampered checkpoint fails to load instead of executing anything.
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"  # must be set before ultralytics is imported

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx_bridge.config import default_model_dir  # noqa: E402

YOLO_REPO = "https://github.com/Abcfsa/YOLOv8_head_detector"
TDDFA_REPO = "https://github.com/cleardusk/3DDFA_V2"


def clone(url: str, dest: Path) -> Path:
    print(f"git clone {url}")
    subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(dest)], check=True)
    return dest


# ---------------------------------------------------------------- YOLO head
def export_yolo(src: Path, out_dir: Path, imgsz: int) -> None:
    from ultralytics import YOLO

    for name in ("nano", "medium"):
        pt = src / f"{name}.pt"
        if not pt.exists():
            print(f"  skipping {pt} (missing)")
            continue
        work = out_dir / f"yolo_head_{name}.pt"
        shutil.copy2(pt, work)  # export writes next to the .pt
        try:
            model = YOLO(str(work))
            print(f"  {name}: classes {model.names}")
            onnx_path = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False))
            print(f"  wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
        finally:
            work.unlink(missing_ok=True)


# ---------------------------------------------------------------- 3DDFA_V2
def _mobilenet_v1(num_classes: int = 62):
    """MobileNet-V1 as defined in 3DDFA_V2/models/mobilenet_v1.py (MIT)."""
    import torch.nn as nn

    class DepthWiseBlock(nn.Module):
        def __init__(self, inp, out, stride=1):
            super().__init__()
            inp, out = int(inp), int(out)
            self.conv_dw = nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False)
            self.bn_dw = nn.BatchNorm2d(inp)
            self.conv_sep = nn.Conv2d(inp, out, 1, 1, 0, bias=False)
            self.bn_sep = nn.BatchNorm2d(out)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.relu(self.bn_dw(self.conv_dw(x)))
            return self.relu(self.bn_sep(self.conv_sep(x)))

    class MobileNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, 3, 2, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
            self.relu = nn.ReLU(inplace=True)
            cfg = [("dw2_1", 32, 64, 1), ("dw2_2", 64, 128, 2), ("dw3_1", 128, 128, 1),
                   ("dw3_2", 128, 256, 2), ("dw4_1", 256, 256, 1), ("dw4_2", 256, 512, 2),
                   ("dw5_1", 512, 512, 1), ("dw5_2", 512, 512, 1), ("dw5_3", 512, 512, 1),
                   ("dw5_4", 512, 512, 1), ("dw5_5", 512, 512, 1), ("dw5_6", 512, 1024, 2),
                   ("dw6", 1024, 1024, 1)]
            self.names = [c[0] for c in cfg]
            for n, i, o, s in cfg:
                setattr(self, n, DepthWiseBlock(i, o, s))
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(1024, num_classes)

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            for n in self.names:
                x = getattr(self, n)(x)
            return self.fc(self.avgpool(x).flatten(1))

    return MobileNet()


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """For the mean/std .pkl: allow numpy array reconstruction only."""

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def export_tddfa(src: Path, out_dir: Path) -> None:
    import numpy as np
    import torch

    ckpt = torch.load(src / "weights" / "mb1_120x120.pth", map_location="cpu", weights_only=True)["state_dict"]
    model = _mobilenet_v1()
    state = model.state_dict()
    for k, v in ckpt.items():
        k = k.replace("module.", "").replace("fc_param.", "fc.")
        if k in state:
            state[k] = v
    missing = [k for k in model.state_dict() if k not in {kk.replace("module.", "").replace("fc_param.", "fc.") for kk in ckpt}]
    if missing:
        raise RuntimeError(f"3DDFA checkpoint is missing {missing[:5]}...")
    model.load_state_dict(state)
    model.eval()

    onnx_path = out_dir / "tddfa_mb1_120.onnx"
    torch.onnx.export(model, (torch.zeros(1, 3, 120, 120),), str(onnx_path), input_names=["input"],
                      output_names=["param"], opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"  wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    with open(src / "configs" / "param_mean_std_62d_120x120.pkl", "rb") as f:
        r = _NumpyOnlyUnpickler(f).load()
    npz = out_dir / "tddfa_param_mean_std.npz"
    np.savez(npz, mean=np.asarray(r["mean"], np.float32), std=np.asarray(r["std"], np.float32))
    print(f"  wrote {npz}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=default_model_dir(), help="output folder (default: %(default)s)")
    ap.add_argument("--yolo-src", type=Path, help="existing clone of YOLOv8_head_detector")
    ap.add_argument("--tddfa-src", type=Path, help="existing clone of 3DDFA_V2")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default 640)")
    ap.add_argument("--skip-yolo", action="store_true")
    ap.add_argument("--skip-tddfa", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if not args.skip_yolo:
            print("YOLOv8 head detectors")
            export_yolo(args.yolo_src or clone(YOLO_REPO, tmp / "yolo"), args.out, args.imgsz)
        if not args.skip_tddfa:
            print("3DDFA_V2")
            export_tddfa(args.tddfa_src or clone(TDDFA_REPO, tmp / "tddfa"), args.out)
    print(f"Done. Models are in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
