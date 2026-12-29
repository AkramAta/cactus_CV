"""Exercise-agnostic motion signature for Gate 1 (Exercise Verification).

WHY:
  Gate 1 answers: "Is the child actually attempting the SELECTED exercise?"
  Combining compact features from legs, trunk, AND arms lets a classifier
  trained on MMASD distinguish ``tree_pose_tr`` and ``squat_sq`` from arm swings,
  drumming, clapping, and other non-target activities.
"""

from __future__ import annotations

import math

import numpy as np

from cactus_cv.features.geometry import (
    estimate_reference_torso,
    get_joint,
    nan_safe,
)
from cactus_cv.features.jump_in_place import extract_jump_features
from cactus_cv.features.single_leg_stance import extract_stance_features
from cactus_cv.features.squat import extract_squat_features
from cactus_cv.schema import PoseFrame

VERIFIER_FEATURE_NAMES: tuple[str, ...] = (
    # Stance cues
    "max_ankle_elevation_ratio",
    "p90_ankle_elevation_ratio",
    "fraction_elevated",
    "standing_knee_angle_mean_deg",
    "raised_knee_angle_min_deg",
    "hip_sway_std_ratio",
    "mean_trunk_tilt_deg",
    # Squat cues
    "min_knee_angle_deg",
    "knee_rom_deg",
    "hip_drop_ratio",
    "hip_below_knee_ratio",
    "max_trunk_lean_deg",
    "knee_symmetry_diff_deg",
    # Jump cues
    "norm_jump_height_ankles",
    "norm_jump_height_hips",
    "peak_upward_vel_ratio",
    # Upper-body motion cues (helps reject arm-swing / clapping / drumming!)
    "wrist_vertical_rom_ratio",
    "wrist_horizontal_std_ratio",
    "wrist_above_shoulder_ratio",
    "shoulder_sway_std_ratio",
)


def extract_verifier_features(
    frames: list[PoseFrame],
    min_vis: float = 0.25,
) -> dict[str, float]:
    """Compute unified motion signature for Gate 1 exercise verification."""
    stance = extract_stance_features(frames, min_vis=min_vis)
    squat = extract_squat_features(frames, min_vis=min_vis)
    jump = extract_jump_features(frames, min_vis=min_vis)

    ref_torso = estimate_reference_torso(frames, min_vis)
    wrist_ys: list[float] = []
    wrist_xs: list[float] = []
    wrist_above_sh = 0
    wrist_checks = 0

    for f in frames:
        ls = get_joint(f, "left_shoulder", min_vis)
        rs = get_joint(f, "right_shoulder", min_vis)
        sh_y = float(np.mean([p[1] for p in (ls, rs) if p is not None])) if (ls is not None or rs is not None) else math.nan

        for side in ("left", "right"):
            w = get_joint(f, f"{side}_wrist", min_vis)
            if w is not None and not math.isnan(ref_torso):
                wrist_ys.append(float(w[1]) / ref_torso)
                wrist_xs.append(float(w[0]) / ref_torso)
                if not math.isnan(sh_y):
                    wrist_checks += 1
                    # Smaller y == higher than shoulder.
                    if float(w[1]) < sh_y:
                        wrist_above_sh += 1

    wrist_v_rom = (nan_safe(wrist_ys, "p90") - nan_safe(wrist_ys, "p10")) if wrist_ys else math.nan
    wrist_h_std = nan_safe(wrist_xs, "std")
    wrist_above_ratio = float(wrist_above_sh) / wrist_checks if wrist_checks > 0 else math.nan

    merged: dict[str, float] = {}
    for src in (stance, squat, jump):
        merged.update(src)
    merged["wrist_vertical_rom_ratio"] = wrist_v_rom
    merged["wrist_horizontal_std_ratio"] = wrist_h_std
    merged["wrist_above_shoulder_ratio"] = wrist_above_ratio

    return {name: merged.get(name, math.nan) for name in VERIFIER_FEATURE_NAMES}
