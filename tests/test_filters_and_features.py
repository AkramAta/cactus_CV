"""Tests for causal One-Euro smoothing and synthetic exercise biomechanics."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.assessment.rules import assess_by_rules, verify_exercise_rules
from cactus_cv.features import (
    extract_jump_features,
    extract_stance_features,
    extract_squat_features,
)
from cactus_cv.filters import OneEuroFilter, PoseSmoother
from cactus_cv.schema import JOINT_INDEX, NUM_JOINTS, PoseFrame


def _make_standing_frame(t: float, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> PoseFrame:
    coords = np.array([
        [500, 180],  # nose
        [460, 230],  # l_shoulder
        [540, 230],  # r_shoulder
        [445, 300],  # l_elbow
        [555, 300],  # r_elbow
        [440, 360],  # l_wrist
        [560, 360],  # r_wrist
        [475, 370],  # l_hip
        [525, 370],  # r_hip
        [475, 480],  # l_knee
        [525, 480],  # r_knee
        [475, 590],  # l_ankle
        [525, 590],  # r_ankle
    ], dtype=np.float32) * scale
    coords[:, 0] += dx
    coords[:, 1] += dy
    vis = np.ones((NUM_JOINTS,), dtype=np.float32) * 0.95
    return PoseFrame(coords=coords, visibility=vis, timestamp_s=t, source="synthetic")


def test_one_euro_filter_reduces_jitter_and_is_causal() -> None:
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    noisy = 100.0 + rng.normal(0.0, 4.0, size=60)
    smoothed = [f(float(x), i / 30.0) for i, x in enumerate(noisy)]
    assert np.std(smoothed[10:]) < np.std(noisy[10:])

    # Dropout joint with visibility=0 must NOT pull coordinates to (0, 0).
    ps = PoseSmoother(min_vis=0.3)
    good = _make_standing_frame(0.0)
    s0 = ps.smooth(good)
    dropped = _make_standing_frame(1 / 30.0)
    dropped.coords[JOINT_INDEX["left_ankle"]] = (0.0, 0.0)
    dropped.visibility[JOINT_INDEX["left_ankle"]] = 0.0
    ps.smooth(dropped)
    recovered = _make_standing_frame(2 / 30.0)
    s2 = ps.smooth(recovered)
    assert s2.point("left_ankle")[0] == pytest.approx(recovered.point("left_ankle")[0], abs=1.0)
    assert s0.point("left_ankle")[1] > 400.0


def test_stance_features_and_scale_invariance() -> None:
    # Good 3.5-second single-leg stance at scale 1.0 vs scale 0.5 (640p vs 1080p!)
    def build_stance(scale: float) -> list[PoseFrame]:
        frames = []
        for i in range(105):  # 3.5 s at 30 fps
            t = i / 30.0
            f = _make_standing_frame(t, scale=scale)
            # Lift right foot clearly and bend right knee
            f.coords[JOINT_INDEX["right_knee"]] = np.array([565, 450], dtype=np.float32) * scale
            f.coords[JOINT_INDEX["right_ankle"]] = np.array([520, 495], dtype=np.float32) * scale
            frames.append(f)
        return frames

    f1 = extract_stance_features(build_stance(1.0))
    f2 = extract_stance_features(build_stance(0.5))
    assert f1["hold_duration_s"] >= 3.2
    assert f1["max_ankle_elevation_ratio"] == pytest.approx(f2["max_ankle_elevation_ratio"], abs=1e-3)
    assert f1["hip_sway_std_ratio"] == pytest.approx(f2["hip_sway_std_ratio"], abs=1e-3)

    ok_ver, _ = verify_exercise_rules("single_leg_stance", f1)
    ok_rule, score, _, _ = assess_by_rules("single_leg_stance", f1)
    assert ok_ver and ok_rule and score >= 80.0

    # Idle standing fails verification & scoring
    idle = [_make_standing_frame(i / 30.0) for i in range(105)]
    f_idle = extract_stance_features(idle)
    assert not verify_exercise_rules("single_leg_stance", f_idle)[0]


def test_squat_good_vs_shallow() -> None:
    # Synthetic 45° oblique squat cycle: stand -> deep bend (knee ~90°) -> stand
    def build_squat(max_drop: float) -> list[PoseFrame]:
        frames = []
        for i in range(60):  # 2 s at 30 fps
            t = i / 30.0
            phase = math.sin(math.pi * i / 59.0)  # 0 -> 1 -> 0
            f = _make_standing_frame(t)
            drop = max_drop * phase
            # Move hips down & back, knees forward slightly
            f.coords[JOINT_INDEX["left_hip"], 1] += drop
            f.coords[JOINT_INDEX["right_hip"], 1] += drop
            f.coords[JOINT_INDEX["left_hip"], 0] -= drop * 0.65
            f.coords[JOINT_INDEX["right_hip"], 0] -= drop * 0.65
            f.coords[JOINT_INDEX["left_knee"], 0] += drop * 0.25
            f.coords[JOINT_INDEX["right_knee"], 0] += drop * 0.25
            f.coords[JOINT_INDEX["left_shoulder"], 1] += drop * 0.9
            f.coords[JOINT_INDEX["right_shoulder"], 1] += drop * 0.9
            f.coords[JOINT_INDEX["left_shoulder"], 0] -= drop * 0.25
            f.coords[JOINT_INDEX["right_shoulder"], 0] -= drop * 0.25
            frames.append(f)
        return frames

    good = extract_squat_features(build_squat(115.0))
    shallow = extract_squat_features(build_squat(30.0))

    assert good["completed_cycle"] == 1.0
    assert good["min_knee_angle_deg"] < 110.0
    assert good["min_knee_angle_deg"] < shallow["min_knee_angle_deg"]

    ok_g, score_g, _, _ = assess_by_rules("squat", good)
    ok_s, score_s, _, _ = assess_by_rules("squat", shallow)
    assert ok_g and not ok_s
    assert score_g > score_s


def test_jump_good_vs_no_flight() -> None:
    frames_jump = []
    for i in range(45):  # 1.5 s at 30 fps
        t = i / 30.0
        dy = 0.0
        if 15 <= i <= 26:  # 11 frames (~0.37 s) airborne
            phase = math.sin(math.pi * (i - 15) / 11.0)
            dy = -90.0 * phase  # smaller y = UP
        frames_jump.append(_make_standing_frame(t, dy=dy))

    f_good = extract_jump_features(frames_jump)
    assert f_good["flight_time_s"] >= 0.25
    assert f_good["norm_jump_height_ankles"] > 0.3
    assert f_good["horizontal_drift_ratio"] == pytest.approx(0.0, abs=1e-3)
    ok_g, score_g, _, _ = assess_by_rules("jump_in_place", f_good)
    assert ok_g and score_g >= 85.0

    # Idle standing: zero flight time
    f_bad = extract_jump_features([_make_standing_frame(i / 30.0) for i in range(45)])
    assert f_bad["flight_time_s"] == 0.0
    assert not verify_exercise_rules("jump_in_place", f_bad)[0]
