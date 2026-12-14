"""The three model families under test, as plain ONNX Runtime wrappers.

All boxes are [x1, y1, x2, y2] in the pixel coordinates of the image passed in.
Every detector accepts an optional ``roi`` (x1, y1, x2, y2): only that part of
the frame is run through the model, at the model's full input size, and the
results are mapped back to frame coordinates. That's the "crop" mode: the head
gets many more of the model's input pixels than it does in a full-frame pass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..runtime import DEFAULT_PROVIDERS, make_session

Box = Tuple[float, float, float, float]


@dataclass
class Detection:
    box: np.ndarray  # [x1, y1, x2, y2] frame pixels
    score: float
    kps: Optional[np.ndarray] = None  # SCRFD: 5x2 (eyes, nose, mouth corners)
    extra: dict = field(default_factory=dict)

    @property
    def w(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def h(self) -> float:
        return float(self.box[3] - self.box[1])

    @property
    def center(self) -> Tuple[float, float]:
        return float(self.box[0] + self.box[2]) / 2, float(self.box[1] + self.box[3]) / 2


# --------------------------------------------------------------------------- geometry
def clip_roi(roi: Sequence[float], width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = roi
    return (max(0, int(math.floor(x1))), max(0, int(math.floor(y1))),
            min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2))))


def letterbox(img: np.ndarray, size: int, pad_value: int = 114, center: bool = True):
    """Resize keeping aspect ratio into a size x size canvas.
    Returns (canvas, scale, (pad_x, pad_y)); frame = (model - pad) / scale."""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad_value, np.uint8)
    px, py = ((size - nw) // 2, (size - nh) // 2) if center else (0, 0)
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, scale, (px, py)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of box a [4] against boxes b [N,4]."""
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.45) -> List[int]:
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        order = order[1:][iou(boxes[i], boxes[order[1:]]) < thresh]
    return keep


def _crop(frame: np.ndarray, roi: Optional[Sequence[float]]):
    if roi is None:
        return frame, 0, 0
    x1, y1, x2, y2 = clip_roi(roi, frame.shape[1], frame.shape[0])
    return frame[y1:y2, x1:x2], x1, y1


# --------------------------------------------------------------------------- YOLO head
class YoloHead:
    """Ultralytics YOLOv8 export: input 1x3xSxS RGB 0..1, output [1, 4+nc, N] (cx, cy, w, h, scores)."""

    def __init__(self, path: Path, providers=DEFAULT_PROVIDERS, conf: float = 0.35):
        self.session = make_session(path, providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.conf = conf

    def detect(self, frame: np.ndarray, roi=None) -> List[Detection]:
        img, ox, oy = _crop(frame, roi)
        if img.size == 0:
            return []
        canvas, scale, (px, py) = letterbox(img, self.size)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        out = self.session.run(None, {self.input_name: blob})[0][0]  # [5, N]
        scores = out[4:].max(axis=0)
        mask = scores > self.conf
        if not mask.any():
            return []
        cx, cy, w, h = out[0, mask], out[1, mask], out[2, mask], out[3, mask]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / scale + ox
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / scale + oy
        s = scores[mask]
        return [Detection(boxes[i], float(s[i])) for i in nms(boxes, s)]


# --------------------------------------------------------------------------- SCRFD
class Scrfd:
    """InsightFace SCRFD with keypoints (det_500m / det_10g)."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, path: Path, providers=DEFAULT_PROVIDERS, size: int = 640, conf: float = 0.5):
        self.session = make_session(path, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        if len(self.output_names) != 9:
            raise ValueError(f"{path.name}: expected an SCRFD model with keypoints (9 outputs)")
        self.size = size
        self.conf = conf
        self._centers = {}

    def _anchor_centers(self, fh: int, fw: int, stride: int) -> np.ndarray:
        key = (fh, fw, stride)
        if key not in self._centers:
            c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            self._centers[key] = np.repeat(c, self.NUM_ANCHORS, axis=0)
        return self._centers[key]

    def detect(self, frame: np.ndarray, roi=None) -> List[Detection]:
        img, ox, oy = _crop(frame, roi)
        if img.size == 0:
            return []
        canvas, scale, (px, py) = letterbox(img, self.size, pad_value=0, center=False)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (self.size, self.size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})
        boxes_all, scores_all, kps_all = [], [], []
        for i, stride in enumerate(self.STRIDES):
            scores = outs[i].reshape(-1)
            bbox = outs[i + 3].reshape(-1, 4) * stride
            kps = outs[i + 6].reshape(-1, 10) * stride
            fh, fw = self.size // stride, self.size // stride
            centers = self._anchor_centers(fh, fw, stride)
            keep = scores >= self.conf
            if not keep.any():
                continue
            c = centers[keep]
            b = bbox[keep]
            boxes_all.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], 1))
            k = kps[keep].reshape(-1, 5, 2) + c[:, None, :]
            kps_all.append(k)
            scores_all.append(scores[keep])
        if not boxes_all:
            return []
        boxes = np.concatenate(boxes_all)
        scores = np.concatenate(scores_all)
        kps = np.concatenate(kps_all)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / scale + ox
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / scale + oy
        kps[..., 0] = (kps[..., 0] - px) / scale + ox
        kps[..., 1] = (kps[..., 1] - py) / scale + oy
        return [Detection(boxes[i], float(scores[i]), kps=kps[i]) for i in nms(boxes, scores, 0.4)]


# --------------------------------------------------------------------------- 3DDFA_V2
def roi_from_face_box(box: Sequence[float]) -> np.ndarray:
    """3DDFA_V2's crop rule (utils/functions.parse_roi_box_from_bbox)."""
    left, top, right, bottom = box[:4]
    old = (right - left + bottom - top) / 2
    cx = (left + right) / 2
    cy = (top + bottom) / 2 + old * 0.14
    size = old * 1.58
    return np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2], np.float32)


def _crop_padded(img: np.ndarray, roi: Sequence[float]) -> np.ndarray:
    """Crop that may extend past the frame (zero padded), like 3DDFA's crop_img."""
    h, w = img.shape[:2]
    sx, sy, ex, ey = [int(round(v)) for v in roi]
    out = np.zeros((max(ey - sy, 1), max(ex - sx, 1), 3), np.uint8)
    x1, y1, x2, y2 = max(sx, 0), max(sy, 0), min(ex, w), min(ey, h)
    if x2 > x1 and y2 > y1:
        out[y1 - sy:y2 - sy, x1 - sx:x2 - sx] = img[y1:y2, x1:x2]
    return out


def matrix_to_angles(R: np.ndarray) -> Tuple[float, float, float]:
    """3DDFA_V2 utils/pose.matrix2angle, in degrees: (yaw, pitch, roll)."""
    if R[2, 0] > 0.998:
        yaw, roll = math.pi / 2, 0.0
        pitch = math.atan2(-R[0, 1], -R[0, 2])
    elif R[2, 0] < -0.998:
        yaw, roll = -math.pi / 2, 0.0
        pitch = math.atan2(R[0, 1], R[0, 2])
    else:
        yaw = math.asin(R[2, 0])
        c = math.cos(yaw)
        pitch = math.atan2(R[2, 1] / c, R[2, 2] / c)
        roll = math.atan2(R[1, 0] / c, R[0, 0] / c)
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


@dataclass
class TddfaResult:
    scale_px: float  # 3D model scale in frame pixels: grows as 1/distance, independent of rotation
    center: Tuple[float, float]  # projected model origin, frame pixels
    yaw: float
    pitch: float
    roll: float
    roi: np.ndarray


class Tddfa:
    """3DDFA_V2 MobileNet-V1 (120x120): regresses a 3x4 affine camera matrix + shape/expression."""

    SIZE = 120

    def __init__(self, path: Path, mean_std: Path, providers=DEFAULT_PROVIDERS):
        self.session = make_session(path, providers)
        self.input_name = self.session.get_inputs()[0].name
        d = np.load(mean_std)
        self.mean, self.std = d["mean"].reshape(-1), d["std"].reshape(-1)

    def fit(self, frame: np.ndarray, roi: Sequence[float]) -> TddfaResult:
        crop = _crop_padded(frame, roi)
        img = cv2.resize(crop, (self.SIZE, self.SIZE), interpolation=cv2.INTER_LINEAR)
        blob = ((img.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]  # BGR, as trained
        param = self.session.run(None, {self.input_name: blob})[0][0] * self.std + self.mean
        P = param[:12].reshape(3, 4)
        r1, r2 = P[0, :3], P[1, :3]
        n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
        s = (n1 + n2) / 2
        R = np.stack([r1 / n1, r2 / n2, np.cross(r1 / n1, r2 / n2)])
        yaw, pitch, roll = matrix_to_angles(R)
        roi = np.asarray(roi, np.float32)
        k = (roi[2] - roi[0]) / self.SIZE
        # 3DDFA's similar_transform: x' = (x - 1) * k + sx, y' = (SIZE - y) * k + sy
        cx = (P[0, 3] - 1) * k + roi[0]
        cy = (self.SIZE - P[1, 3]) * k + roi[1]
        return TddfaResult(float(s * k), (float(cx), float(cy)), yaw, pitch, roll, roi)
