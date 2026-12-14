"""ONNX Runtime session creation shared by all models (same rules as the RVM bridge)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

log = logging.getLogger(__name__)

DEFAULT_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")
_preloaded = False


def make_session(model_path: Path, providers: Sequence[str] = DEFAULT_PROVIDERS):
    """Create an InferenceSession on the first available provider in ``providers``."""
    global _preloaded
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    wanted = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in wanted and not _preloaded and hasattr(ort, "preload_dlls"):
        # Loads CUDA/cuDNN from the nvidia-* pip packages installed by
        # `pip install onnxruntime-gpu[cuda,cudnn]` (onnxruntime >= 1.21).
        try:
            ort.preload_dlls()
        except Exception as exc:
            log.debug("preload_dlls: %s", exc)
        _preloaded = True

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 2 if log.isEnabledFor(logging.DEBUG) else 3
    session = ort.InferenceSession(str(model_path), sess_options=so, providers=wanted)
    used = session.get_providers()
    device = "cuda" if any(p in used for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider")) else "cpu"
    log.info("%s on %s", Path(model_path).name, device)
    return session
