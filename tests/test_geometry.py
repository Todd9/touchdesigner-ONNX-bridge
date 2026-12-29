"""Mounting geometry: angle conventions, wall conversion, solving the camera's angles."""
import math

import numpy as np
import pytest

from onnx_bridge.head.geometry import (angles_from_rotation, focal_px, rotation_from_angles, solve_mounting,
                                       to_wall)
from onnx_bridge.head.stats import wall_coords

W, H = 1920, 1080
F = focal_px(W, 78.0)


def project(point_wall, rot, cam_height):
    """Wall point (x, height above floor, out) -> pixel (u, v) and depth along the axis."""
    p = np.array([point_wall[0], point_wall[1] - cam_height, point_wall[2]])
    pc = rot.T @ p
    return W / 2 + F * pc[0] / pc[2], H / 2 + F * pc[1] / pc[2], pc[2]


@pytest.mark.parametrize("angles", [(0, 0, 0), (15, 0, 0), (14, -3, 1.5), (20, 6, -2)])
def test_angles_round_trip(angles):
    assert angles_from_rotation(rotation_from_angles(*angles)) == pytest.approx(angles, abs=1e-9)


def test_tilt_only_matches_the_earlier_conversion():
    r = rotation_from_angles(15.0)
    for u, v, z in ((960, 540, 2.0), (300, 900, 1.2), (1700, 100, 3.0)):
        assert to_wall(u, v, z, W, H, F, r, 2.13) == pytest.approx(wall_coords(u, v, z, W, H, F, 15.0, 2.13))


def test_positive_yaw_looks_toward_wall_plus_x_and_positive_tilt_looks_down():
    fwd = rotation_from_angles(10, 20, 0)[:, 2]
    assert fwd[0] > 0 and fwd[1] < 0


@pytest.mark.parametrize("angles", [(15, 0, 0), (14, -3, 1.5), (18, 5, -2), (0, 0, 0)])
def test_solve_mounting_recovers_angles_and_depths(angles):
    cam_h, eye_h = 2.13, 1.65
    rot = rotation_from_angles(*angles)
    marks, true_depth = {}, {}
    for label, d in (("near", 0.9), ("far", 2.4)):
        u, v, z = project((0.0, eye_h, d), rot, cam_h)
        marks[label] = (u, v, d)
        true_depth[label] = z
    m = solve_mounting(marks, W, H, F, eye_h, cam_h)
    assert (m.tilt, m.yaw, m.roll) == pytest.approx(angles, abs=1e-6)
    assert m.residual_deg == pytest.approx(0, abs=1e-3)  # acos near 1 is only good to ~1e-6 deg
    for label in marks:
        assert m.depths[label] == pytest.approx(true_depth[label], rel=1e-9)
    # a level camera's depth is the floor distance
    if angles == (0, 0, 0):
        assert m.depths["far"] == pytest.approx(2.4)


def test_wrong_eye_height_shows_up_as_tilt_error_not_a_crash():
    rot = rotation_from_angles(15, 0, 0)
    marks = {l: (*project((0, 1.65, d), rot, 2.13)[:2], d) for l, d in (("near", 0.9), ("far", 2.4))}
    m = solve_mounting(marks, W, H, F, eye_height=1.60, cam_height=2.13)  # 5 cm off
    assert abs(m.tilt - 15) < 3  # biased, the near mark dominates
    assert m.residual_deg > 0.1  # and the two marks disagree, which is reported


def test_solve_mounting_refuses_useless_marks():
    with pytest.raises(ValueError):
        solve_mounting({"near": (960, 540, 0.9)}, W, H, F, 1.65, 2.13)
    with pytest.raises(ValueError):
        solve_mounting({"near": (960, 540, 0.9), "far": (960, 600, 2.4)}, W, H, F, 2.12, 2.13)
