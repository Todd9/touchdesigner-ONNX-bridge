"""Camera mounting geometry: rotation, wall coordinates, and solving the
camera's angles from calibration.

Frames
  camera: OpenCV convention, x right, y DOWN, z forward along the optical axis
          (pixel u right, v down; principal point = image centre).
  wall:   x along the wall (the camera's right), y UP (added to the camera
          height to give height above the floor), z out from the wall.

Angles (degrees), applied to a level camera looking straight out from the wall:
  tilt  pitch down from level (positive = looking down)
  yaw   pan; positive = looking toward wall +x (the camera's right)
  roll  about the optical axis; positive = the camera's right side up

    R_wall_from_camera = Ry(yaw) . Rx(tilt) . Rz(roll) . M0,   M0 = diag(1, -1, 1)

With yaw = roll = 0 this is exactly the earlier tilt-only conversion. Note
M0 is a reflection: the wall frame (right, up, out toward the viewer) has the
opposite handedness to the camera frame, so R has determinant -1.

Solving the mounting (``solve_mounting``): at each calibration mark the
person's eyes are at a known wall position (0, eye_height - cam_height,
distance): the marks sit on the line straight out from the lens. Their eye
midpoint in the image gives the direction of that point in camera space. The
rotation that best maps the camera-space directions onto the wall-space ones
(Kabsch / Wahba, with the cross product added so two marks determine it) is
the camera's mounting. Two marks give four equations for three angles, so the
leftover misfit (``residual_deg``) is a consistency check: a wrong eye
height, camera height or field of view shows up there.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

M0 = np.diag([1.0, -1.0, 1.0])


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_from_angles(tilt: float, yaw: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Wall-from-camera rotation for the given mounting angles (degrees)."""
    return _ry(math.radians(yaw)) @ _rx(math.radians(tilt)) @ _rz(math.radians(roll)) @ M0


def angles_from_rotation(r: np.ndarray) -> Tuple[float, float, float]:
    """Inverse of rotation_from_angles: (tilt, yaw, roll) in degrees."""
    a = r @ M0  # M0 is its own inverse
    fwd = a[:, 2]
    tilt = math.asin(max(-1.0, min(1.0, -fwd[1])))
    yaw = math.atan2(fwd[0], fwd[2])
    rz = (_ry(yaw) @ _rx(tilt)).T @ a
    roll = math.atan2(rz[1, 0], rz[0, 0])
    return math.degrees(tilt), math.degrees(yaw), math.degrees(roll)


def focal_px(width: int, hfov_deg: float) -> float:
    return (width / 2) / math.tan(math.radians(hfov_deg) / 2)


def camera_ray(u: float, v: float, width: int, height: int, focal: float) -> np.ndarray:
    """Unit direction of pixel (u, v) in camera coordinates."""
    d = np.array([(u - width / 2) / focal, (v - height / 2) / focal, 1.0])
    return d / np.linalg.norm(d)


def to_wall(u: float, v: float, depth: float, width: int, height: int, focal: float,
            rotation: np.ndarray, cam_height: float) -> Tuple[float, float, float]:
    """Pixel + depth along the optical axis -> wall (x, height above floor, out)."""
    pc = np.array([(u - width / 2) * depth / focal, (v - height / 2) * depth / focal, depth])
    x, up, out = rotation @ pc
    return float(x), float(cam_height + up), float(out)


@dataclass
class Mounting:
    tilt: float
    yaw: float
    roll: float
    rotation: np.ndarray
    residual_deg: float  # how well the marks agree with one rotation
    depths: Dict[str, float]  # each mark's depth along the camera axis, metres


def _kabsch(cam_dirs: Sequence[np.ndarray], wall_dirs: Sequence[np.ndarray]) -> np.ndarray:
    """Rotation R minimising sum |R c_i - w_i|^2."""
    h = sum(np.outer(c, w) for c, w in zip(cam_dirs, wall_dirs))
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def solve_mounting(marks: Dict[str, Tuple[float, float, float]], width: int, height: int, focal: float,
                   eye_height: float, cam_height: float) -> Mounting:
    """Camera angles from eye pixels at marks straight out from the lens.

    marks: label -> (eye_u, eye_v, distance out from the wall to the face, m).
    Needs at least two marks at different distances, and eye_height != cam_height.
    """
    if len(marks) < 2:
        raise ValueError("need at least two calibration marks (near and far)")
    if abs(eye_height - cam_height) < 0.05:
        raise ValueError("eye height and camera height are nearly equal: the marks give no vertical angle")
    labels = list(marks)
    # M0 flips y (camera y is down, wall y is up), which also flips handedness,
    # so solve for the proper rotation A in R = A . M0 using M0-flipped rays.
    cam = [M0 @ camera_ray(marks[l][0], marks[l][1], width, height, focal) for l in labels]
    wall_pts = {l: np.array([0.0, eye_height - cam_height, marks[l][2]]) for l in labels}
    wall = [wall_pts[l] / np.linalg.norm(wall_pts[l]) for l in labels]
    # the cross products pin down the rotation about the plane the rays share
    cx_c, cx_w = np.cross(cam[0], cam[-1]), np.cross(wall[0], wall[-1])
    if np.linalg.norm(cx_c) < 1e-6 or np.linalg.norm(cx_w) < 1e-6:
        raise ValueError("the marks are in the same direction from the camera; use marks further apart")
    a = _kabsch(cam + [cx_c / np.linalg.norm(cx_c)], wall + [cx_w / np.linalg.norm(cx_w)])
    residual = max(math.degrees(math.acos(max(-1.0, min(1.0, float((a @ c) @ w))))) for c, w in zip(cam, wall))
    r = a @ M0
    # depth along the camera axis = z of the wall point in camera coordinates
    depths = {l: float((r.T @ wall_pts[l])[2]) for l in labels}
    tilt, yaw, roll = angles_from_rotation(r)
    return Mounting(tilt, yaw, roll, r, residual, depths)
