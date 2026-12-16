"""Robust Video Matting inference with ONNX Runtime.

Two things keep this fast enough for 1080p60:

1. The pixel conversion work (uint8 -> float, BGR -> RGB, HWC -> CHW, and the
   reverse for the outputs) is baked into the ONNX graph, so it runs on the GPU
   instead of in numpy. The wrapped model takes the camera frame exactly as
   OpenCV delivers it (uint8 BGR) and returns uint8 alpha.
2. RVM's recurrent state never leaves the GPU: it is kept as OrtValues and fed
   back through IO binding each frame.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

WRAP_SUFFIX = "_bridge_v5.onnx"
_REC_IN = ["r1i", "r2i", "r3i", "r4i"]
_REC_OUT = ["r1o", "r2o", "r3o", "r4o"]
# Image outputs of the wrapped model, in binding order.
IMAGE_OUTPUTS = ["pha_u8", "fgr_bgr_u8", "rgba_cam_u8", "rgba_fgr_u8", "rgba_cam_pm_u8", "rgba_fgr_pm_u8",
                 "rgba_raw_u8", "rgba_matted_u8"]


# --------------------------------------------------------------------------
# Graph wrapping
# --------------------------------------------------------------------------
def wrap_model(src_path: Path, dst_path: Path) -> Path:
    """Add uint8 BGR input and uint8 outputs around an official RVM model.

    New inputs:  ``src_bgr_u8`` [1, H, W, 3] uint8 (OpenCV frame, batch of 1)
    New outputs: ``pha_u8`` [1, 1, H, W] uint8, ``fgr_bgr_u8`` [1, H, W, 3] uint8,
                 ``rgba_cam_u8`` / ``rgba_fgr_u8`` [1, H, W, 4] uint8: camera (or
                 predicted foreground) colour with straight alpha, and
                 ``rgba_cam_pm_u8`` / ``rgba_fgr_pm_u8``: the same premultiplied.
                 ``rgba_raw_u8``: camera colour, opaque.
                 ``rgba_matted_u8``: person over the ``bg_rgb`` colour, opaque.
    New input:   ``bg_rgb`` [3] float32 in 0..1, the colour for rgba_matted_u8.
    The recurrent inputs/outputs and ``downsample_ratio`` are unchanged.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    g = model.graph

    src_in = next(i for i in g.input if i.name == "src")
    src_elem = src_in.type.tensor_type.elem_type  # FLOAT or FLOAT16

    # ---- input side: uint8 NHWC BGR -> float NCHW RGB in [0, 1] ----------
    g.input.remove(src_in)
    g.input.insert(
        0, helper.make_tensor_value_info("src_bgr_u8", TensorProto.UINT8, [1, "height", "width", 3])
    )
    consts = [
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "bridge_inv255"),
        numpy_helper.from_array(np.array(255.0, dtype=np.float32), "bridge_255"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "bridge_half"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "bridge_zero"),
        numpy_helper.from_array(np.array([2, 1, 0], dtype=np.int64), "bridge_bgr_idx"),
    ]
    g.input.append(helper.make_tensor_value_info("bg_rgb", TensorProto.FLOAT, [3]))
    consts += [
        numpy_helper.from_array(np.array([1, 1, 1, 3], dtype=np.int64), "bridge_bg_shape"),
    ]
    g.initializer.extend(consts)

    pre = [
        helper.make_node("Cast", ["src_bgr_u8"], ["bridge_src_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["bridge_src_f", "bridge_inv255"], ["bridge_src_n"]),
        helper.make_node("Gather", ["bridge_src_n", "bridge_bgr_idx"], ["bridge_src_rgb"], axis=3),
    ]
    if src_elem == TensorProto.FLOAT16:
        pre += [
            helper.make_node("Transpose", ["bridge_src_rgb"], ["bridge_src_nchw"], perm=[0, 3, 1, 2]),
            helper.make_node("Cast", ["bridge_src_nchw"], ["src"], to=TensorProto.FLOAT16),
        ]
    else:
        pre.append(helper.make_node("Transpose", ["bridge_src_rgb"], ["src"], perm=[0, 3, 1, 2]))

    # ---- output side: float [0,1] -> uint8 ---------------------------------
    def to_u8(name_in: str, name_out: str) -> list:
        return [
            helper.make_node("Cast", [name_in], [f"{name_out}_f"], to=TensorProto.FLOAT),
            helper.make_node("Mul", [f"{name_out}_f", "bridge_255"], [f"{name_out}_s"]),
            helper.make_node("Add", [f"{name_out}_s", "bridge_half"], [f"{name_out}_r"]),
            helper.make_node("Clip", [f"{name_out}_r", "bridge_zero", "bridge_255"], [f"{name_out}_c"]),
            helper.make_node("Cast", [f"{name_out}_c"], [name_out], to=TensorProto.UINT8),
        ]

    post = to_u8("pha", "pha_u8")
    post += to_u8("fgr", "bridge_fgr_u8_nchw")
    post += [
        helper.make_node("Transpose", ["bridge_fgr_u8_nchw"], ["bridge_fgr_u8_rgb"], perm=[0, 2, 3, 1]),
        helper.make_node("Gather", ["bridge_fgr_u8_rgb", "bridge_bgr_idx"], ["fgr_bgr_u8"], axis=3),
        # RGBA assembled on the GPU (standard order for Spout receivers), so
        # the CPU doesn't have to reorder or merge channels.
        helper.make_node("Transpose", ["pha_u8"], ["bridge_pha_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Gather", ["src_bgr_u8", "bridge_bgr_idx"], ["bridge_src_rgb_u8"], axis=3),
        helper.make_node("Concat", ["bridge_src_rgb_u8", "bridge_pha_nhwc"], ["rgba_cam_u8"], axis=3),
        helper.make_node("Concat", ["bridge_fgr_u8_rgb", "bridge_pha_nhwc"], ["rgba_fgr_u8"], axis=3),
        # Premultiplied versions, computed in float before rounding.
        helper.make_node("Transpose", ["pha_u8_f"], ["bridge_pha_f_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Mul", ["bridge_src_rgb", "bridge_pha_f_nhwc"], ["bridge_cam_pm_f"]),
        helper.make_node("Transpose", ["bridge_fgr_u8_nchw_f"], ["bridge_fgr_f_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Mul", ["bridge_fgr_f_nhwc", "bridge_pha_f_nhwc"], ["bridge_fgr_pm_f"]),
    ]
    post += to_u8("bridge_cam_pm_f", "bridge_cam_pm_u8")
    post += to_u8("bridge_fgr_pm_f", "bridge_fgr_pm_u8")
    post += [
        helper.make_node("Concat", ["bridge_cam_pm_u8", "bridge_pha_nhwc"], ["rgba_cam_pm_u8"], axis=3),
        helper.make_node("Concat", ["bridge_fgr_pm_u8", "bridge_pha_nhwc"], ["rgba_fgr_pm_u8"], axis=3),
        # Opaque alpha plane (255) and the virtual-webcam images.
        helper.make_node("Shape", ["bridge_pha_nhwc"], ["bridge_pha_shape"]),
        helper.make_node("ConstantOfShape", ["bridge_pha_shape"], ["bridge_opaque"],
                         value=helper.make_tensor("bridge_255_u8", TensorProto.UINT8, [1], [255])),
        helper.make_node("Concat", ["bridge_src_rgb_u8", "bridge_opaque"], ["rgba_raw_u8"], axis=3),
        # matted = bg + (camera - bg) * alpha
        helper.make_node("Reshape", ["bg_rgb", "bridge_bg_shape"], ["bridge_bg_nhwc"]),
        helper.make_node("Sub", ["bridge_src_rgb", "bridge_bg_nhwc"], ["bridge_matted_d"]),
        helper.make_node("Mul", ["bridge_matted_d", "bridge_pha_f_nhwc"], ["bridge_matted_m"]),
        helper.make_node("Add", ["bridge_matted_m", "bridge_bg_nhwc"], ["bridge_matted_f"]),
    ]
    post += to_u8("bridge_matted_f", "bridge_matted_u8")
    post.append(helper.make_node("Concat", ["bridge_matted_u8", "bridge_opaque"], ["rgba_matted_u8"], axis=3))

    nodes = list(g.node)
    del g.node[:]
    g.node.extend(pre + nodes + post)

    keep = [o for o in g.output if o.name in _REC_OUT]
    del g.output[:]
    g.output.extend(
        [
            helper.make_tensor_value_info("pha_u8", TensorProto.UINT8, [1, 1, "height", "width"]),
            helper.make_tensor_value_info("fgr_bgr_u8", TensorProto.UINT8, [1, "height", "width", 3]),
            helper.make_tensor_value_info("rgba_cam_u8", TensorProto.UINT8, [1, "height", "width", 4]),
            helper.make_tensor_value_info("rgba_fgr_u8", TensorProto.UINT8, [1, "height", "width", 4]),
            helper.make_tensor_value_info("rgba_cam_pm_u8", TensorProto.UINT8, [1, "height", "width", 4]),
            helper.make_tensor_value_info("rgba_fgr_pm_u8", TensorProto.UINT8, [1, "height", "width", 4]),
            helper.make_tensor_value_info("rgba_raw_u8", TensorProto.UINT8, [1, "height", "width", 4]),
            helper.make_tensor_value_info("rgba_matted_u8", TensorProto.UINT8, [1, "height", "width", 4]),
        ]
        + keep
    )

    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".tmp")
    onnx.save(model, str(tmp))
    tmp.replace(dst_path)
    return dst_path


def wrapped_path_for(model_path: Path) -> Path:
    return model_path.with_name(model_path.stem + WRAP_SUFFIX)


def ensure_wrapped(model_path: Path) -> Path:
    dst = wrapped_path_for(model_path)
    if dst.exists() and dst.stat().st_mtime >= model_path.stat().st_mtime:
        return dst
    log.info("Preparing %s for the bridge (one-time)...", model_path.name)
    return wrap_model(model_path, dst)


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class RVMEngine:
    def __init__(self, model_path: Path, providers: List[str], downsample_ratio: float = 0.25,
                 trt_cache_dir: Optional[Path] = None):
        import onnxruntime as ort

        self._ort = ort
        wrapped = ensure_wrapped(Path(model_path))
        self.model_name = Path(model_path).name

        available = set(ort.get_available_providers())
        wanted = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in wanted and hasattr(ort, "preload_dlls"):
            # Loads CUDA/cuDNN from the nvidia-* pip packages installed by
            # `pip install onnxruntime-gpu[cuda,cudnn]` (onnxruntime >= 1.21).
            try:
                ort.preload_dlls()
            except Exception as exc:
                log.debug("preload_dlls: %s", exc)
        provider_args = []
        for p in wanted:
            if p == "TensorrtExecutionProvider":
                opts = {"trt_fp16_enable": True}
                if trt_cache_dir is not None:
                    trt_cache_dir.mkdir(parents=True, exist_ok=True)
                    opts.update({"trt_engine_cache_enable": True, "trt_engine_cache_path": str(trt_cache_dir)})
                provider_args.append((p, opts))
            else:
                provider_args.append(p)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # ONNX Runtime warns that it inserts a Memcpy node for CUDA. That node
        # copies the 4-byte downsample_ratio input to the GPU and is harmless,
        # so only show ORT warnings when debugging.
        so.log_severity_level = 2 if log.isEnabledFor(logging.DEBUG) else 3
        try:
            self.session = ort.InferenceSession(str(wrapped), sess_options=so, providers=provider_args)
        except Exception as exc:  # e.g. TensorRT libraries missing
            fallback = [p for p in provider_args if (p if isinstance(p, str) else p[0]) != "TensorrtExecutionProvider"]
            if len(fallback) == len(provider_args):
                raise
            log.warning("TensorRT provider failed (%s); retrying without it", exc)
            self.session = ort.InferenceSession(str(wrapped), sess_options=so, providers=fallback)

        self.providers = self.session.get_providers()
        gpu = any(p in self.providers for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider"))
        self.device = "cuda" if gpu else "cpu"
        rec_type = next(i.type for i in self.session.get_inputs() if i.name == "r1i")
        self.rec_dtype = np.float16 if "float16" in rec_type else np.float32
        log.info("RVM %s on %s (providers: %s)", self.model_name, self.device, ", ".join(self.providers))

        self._ratio = float(downsample_ratio)
        self._shape: Optional[Tuple[int, int]] = None
        self._rec = None
        self.reset()
        self.last_ms = 0.0

    # ---- state ------------------------------------------------------------
    @property
    def downsample_ratio(self) -> float:
        return self._ratio

    @downsample_ratio.setter
    def downsample_ratio(self, value: float) -> None:
        value = float(min(max(value, 0.05), 1.0))
        if value != self._ratio:
            self._ratio = value
            self.reset()  # recurrent state shapes depend on the ratio

    def reset(self) -> None:
        """Clear RVM's temporal memory (use after cuts or if it latches onto
        a wrong object)."""
        zero = np.zeros((1, 1, 1, 1), dtype=self.rec_dtype)
        self._rec = [self._ort.OrtValue.ortvalue_from_numpy(zero, self.device, 0) for _ in _REC_IN]

    # ---- inference ----------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, outputs=("pha_u8",), bg_rgb=(0.0, 1.0, 0.0)) -> dict:
        """Run one frame.

        ``outputs`` names the images to copy back to the CPU (see
        IMAGE_OUTPUTS); everything else stays on the GPU. Returns a dict of
        name -> uint8 array without the batch axis: ``pha_u8`` is HxW,
        ``fgr_bgr_u8`` HxWx3 (BGR), ``rgba_*`` HxWx4 (RGBA). ``bg_rgb`` (0..1)
        is the background colour for ``rgba_matted_u8``.
        """
        h, w = frame_bgr.shape[:2]
        if self._shape != (h, w):
            self._shape = (h, w)
            self.reset()

        t0 = time.perf_counter()
        src = np.ascontiguousarray(frame_bgr[None, ...])
        binding = self.session.io_binding()
        binding.bind_cpu_input("src_bgr_u8", src)
        for name, val in zip(_REC_IN, self._rec):
            binding.bind_ortvalue_input(name, val)
        binding.bind_cpu_input("downsample_ratio", np.array([self._ratio], dtype=np.float32))
        binding.bind_cpu_input("bg_rgb", np.asarray(bg_rgb, dtype=np.float32).reshape(3))

        wanted = set(outputs)
        for name in IMAGE_OUTPUTS:
            binding.bind_output(name, "cpu" if name in wanted else self.device)
        for name in _REC_OUT:
            binding.bind_output(name, self.device)

        self.session.run_with_iobinding(binding)
        outs = binding.get_outputs()
        n = len(IMAGE_OUTPUTS)
        self._rec = outs[n:n + 4]
        result = {}
        for i, name in enumerate(IMAGE_OUTPUTS):
            if name in wanted:
                arr = outs[i].numpy()[0]
                result[name] = arr[0] if name == "pha_u8" else arr
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return result
