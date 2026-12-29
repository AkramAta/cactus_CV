"""Unit tests for canonical skeleton schema mapping and scale-invariant geometry."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.features.geometry import compute_angle_deg, trunk_tilt_from_vertical_deg
from cactus_cv.schema import (
    CANONICAL_JOINTS,
    JOINT_INDEX,
    NUM_JOINTS,
    from_openpose_kdst,
    from_openpose_mmasd,
)


def test_canonical_joint_count() -> None:
    assert NUM_JOINTS == 13
    assert len(CANONICAL_JOINTS) == 13
    assert JOINT_INDEX["left_ankle"] == 11
    assert JOINT_INDEX["right_ankle"] == 12


def test_compute_angle_deg_exact_values() -> None:
    # 90-degree right angle at origin
    a = np.array([0.0, -1.0])
    b = np.array([0.0, 0.0])
    c = np.array([1.0, 0.0])
    assert compute_angle_deg(a, b, c) == pytest.approx(90.0, abs=1e-4)

    # 180-degree straight line
    a2 = np.array([0.0, -10.0])
    c2 = np.array([0.0, 10.0])
    assert compute_angle_deg(a2, b, c2) == pytest.approx(180.0, abs=1e-4)

    # Degenerate zero-length segment -> NaN
    assert math.isnan(compute_angle_deg(b, b, c))


def test_trunk_tilt_vertical() -> None:
    # Straight up in image coordinates (shoulder y < hip y)
    assert trunk_tilt_from_vertical_deg(np.array([100.0, 200.0]), np.array([100.0, 350.0])) == pytest.approx(0.0, abs=1e-4)
    # 45-degree lean
    assert trunk_tilt_from_vertical_deg(np.array([150.0, 250.0]), np.array([100.0, 300.0])) == pytest.approx(45.0, abs=1e-4)


def test_openpose_converters_handle_missing_joints() -> None:
    pose = [0.0] * 50
    scores = [0.0] * 25
    # Set LHip (idx 12) visible and LAnkle (idx 14) missing (0,0,0)
    pose[12 * 2], pose[12 * 2 + 1], scores[12] = 100.0, 200.0, 0.9
    pf_kdst = from_openpose_kdst(pose, scores, timestamp_s=0.1)
    assert pf_kdst.vis("left_hip") == pytest.approx(0.9)
    assert pf_kdst.vis("left_ankle") == 0.0

    kp = [0.0] * 75
    kp[14 * 3], kp[14 * 3 + 1], kp[14 * 3 + 2] = 320.0, 480.0, 0.8
    pf_mmasd = from_openpose_mmasd(kp, timestamp_s=0.2)
    assert pf_mmasd.vis("left_ankle") == pytest.approx(0.8)
    assert tuple(pf_mmasd.point("left_ankle")) == pytest.approx((320.0, 480.0))
