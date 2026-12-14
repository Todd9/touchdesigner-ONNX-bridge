"""Find model files, downloading the ones that have a stable public URL.

Downloaded at runtime (not stored in this repo):
  scrfd_500m.onnx  SCRFD-0.5GF with 5 keypoints, from InsightFace's buffalo_sc pack (15 MB)
  scrfd_10g.onnx   SCRFD-10GF with 5 keypoints, from InsightFace's buffalo_l pack (one-time 290 MB
                   download, of which only the 17 MB detector is kept)
InsightFace's code is MIT, but its pretrained models are for non-commercial
research use only; check their terms before using them in paid work.

Exported once on your machine with tools/export_models.py (needs PyTorch):
  yolo_head_nano.onnx, yolo_head_medium.onnx, tddfa_mb1_120.onnx, tddfa_param_mean_std.npz
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

INSIGHTFACE = "https://github.com/deepinsight/insightface/releases/download/v0.7/{}"
ZIPPED = {
    "scrfd_500m.onnx": ("buffalo_sc.zip", "det_500m.onnx"),
    "scrfd_10g.onnx": ("buffalo_l.zip", "det_10g.onnx"),
}
EXPORTED = {"yolo_head_nano.onnx", "yolo_head_medium.onnx", "tddfa_mb1_120.onnx", "tddfa_param_mean_std.npz"}


class ModelMissing(RuntimeError):
    pass


def _download(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".part")
    log.info("Downloading %s ...", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(target)


def ensure(name: str, model_dir: Path) -> Path:
    """Return the path of model file ``name``, downloading it if possible."""
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / name
    if target.exists() and target.stat().st_size > 0:
        return target
    if name in ZIPPED:
        zip_name, member = ZIPPED[name]
        zpath = model_dir / zip_name
        _download(INSIGHTFACE.format(zip_name), zpath)
        try:
            with zipfile.ZipFile(zpath) as z:
                entry = next(n for n in z.namelist() if n.endswith(member))
                with z.open(entry) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        finally:
            zpath.unlink(missing_ok=True)
        log.info("Saved %s (%.1f MB)", target, target.stat().st_size / 1e6)
        return target
    if name in EXPORTED:
        raise ModelMissing(f"{target} not found. Run `python tools/export_models.py` once (needs "
                           f"`pip install ultralytics`) to create it.")
    raise ModelMissing(f"{target} not found")
