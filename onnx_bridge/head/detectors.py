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
        self._cache_frame = None  # the frame the cache below belongs to (held, so its id can't be reused)
        self._cache: dict = {}

    def _anchor_centers(self, fh: int, fw: int, stride: int) -> np.ndarray:
        key = (fh, fw, stride)
        if key not in self._centers:
            c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            self._centers[key] = np.repeat(c, self.NUM_ANCHORS, axis=0)
        return self._centers[key]

    # ---- batching: several regions of one frame in a single model call ----
    # The model's batch size is fixed at 1, but its input height is free, so
    # the regions are letterboxed into size x size tiles stacked vertically
    # and run as one tall image. For a model this small most of the time per
    # call is overhead (copies, kernel launches, sync), so two regions cost
    # little more than one. Each tile is letterboxed top-left, so a band of
    # padding usually separates the content of neighbouring tiles.

    def prefetch(self, frame: np.ndarray, rois: Sequence[Optional[Sequence[float]]]) -> None:
        """Run all ``rois`` (None = whole frame) of ``frame`` in one call; later
        ``detect`` calls for the same frame and region return the cached result."""
        keys = []
        for r in rois:
            k = self._key(r)
            if k not in keys:
                keys.append(k)
        if self._cache_frame is not frame:
            self._cache_frame, self._cache = frame, {}
        todo = [k for k in keys if k not in self._cache]
        if todo:
            for k, dets in zip(todo, self._run(frame, [None if k is None else k for k in todo])):
                self._cache[k] = dets

    @staticmethod
    def _key(roi):
        return None if roi is None else tuple(int(round(v)) for v in roi)

    def detect(self, frame: np.ndarray, roi=None) -> List[Detection]:
        key = self._key(roi)
        if self._cache_frame is frame and key in self._cache:
            return self._cache[key]
        if self._cache_frame is not frame:
            self._cache_frame, self._cache = frame, {}
        dets = self._run(frame, [key])[0]
        self._cache[key] = dets
        return dets

    def _run(self, frame: np.ndarray, rois) -> List[List[Detection]]:
        S = self.size
        tiles, maps = [], []
        for roi in rois:
            img, ox, oy = _crop(frame, roi)
            if img.size == 0:
                img, ox, oy = np.zeros((S, S, 3), np.uint8), 0, 0
            canvas, scale, (px, py) = letterbox(img, S, pad_value=0, center=False)
            tiles.append(canvas)
            maps.append((scale, px, py, ox, oy))
        stacked = tiles[0] if len(tiles) == 1 else np.vstack(tiles)
        H = stacked.shape[0]
        blob = cv2.dnn.blobFromImage(stacked, 1 / 128.0, (S, H), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})
        per_tile = [([], [], []) for _ in rois]
        for i, stride in enumerate(self.STRIDES):
            scores = outs[i].reshape(-1)
            keep = scores >= self.conf
            if not keep.any():
                continue
            bbox = outs[i + 3].reshape(-1, 4)[keep] * stride
            kps = outs[i + 6].reshape(-1, 10)[keep] * stride
            c = self._anchor_centers(H // stride, S // stride, stride)[keep]
            sc = scores[keep]
            tile = np.minimum((c[:, 1] // S).astype(int), len(rois) - 1)
            for t in np.unique(tile):
                m = tile == t
                ct = c[m].copy()
                ct[:, 1] -= t * S
                b = bbox[m]
                per_tile[t][0].append(np.stack([ct[:, 0] - b[:, 0], ct[:, 1] - b[:, 1],
                                                ct[:, 0] + b[:, 2], ct[:, 1] + b[:, 3]], 1))
                per_tile[t][1].append(sc[m])
                per_tile[t][2].append(kps[m].reshape(-1, 5, 2) + ct[:, None, :])
        results = []
        for (boxes_l, scores_l, kps_l), (scale, px, py, ox, oy) in zip(per_tile, maps):
            if not boxes_l:
                results.append([])
                continue
            boxes, scores, kps = np.concatenate(boxes_l), np.concatenate(scores_l), np.concatenate(kps_l)
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / scale + ox
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / scale + oy
            kps[..., 0] = (kps[..., 0] - px) / scale + ox
            kps[..., 1] = (kps[..., 1] - py) / scale + oy
            results.append([Detection(boxes[i], float(scores[i]), kps=kps[i]) for i in nms(boxes, scores, 0.4)])
        return results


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
