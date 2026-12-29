"""Biomechanical feature extractor for Squat.

Core physical signal (Quasi-Static Joint Flexion):
  1. Knee angle trajectory: standing (~170°) -> bottom (<=110°) -> standing (~170°)
  2. Hip vertical drop normalized by torso length
  3. Hip-below-knee depth indicator (negative y diff means hips dropped below knees)
  4. Trunk forward lean angle from vertical
  5. Left/right knee symmetry difference
  6. Horizontal ankle drift (feet should stay planted)
"""

from __future__ import annotations

import math

import numpy as np

from cactus_cv.features.geometry import (
    estimate_reference_torso,
    get_joint,
    knee_angles,
    midpoint_if_valid,
    nan_safe,
    trunk_tilt_from_vertical_deg,
)
from cactus_cv.schema import PoseFrame

SQUAT_FEATURE_NAMES: tuple[str, ...] = (
    "min_knee_angle_deg",
    "start_knee_angle_deg",
    "end_knee_angle_deg",
    "knee_rom_deg",
    "hip_drop_ratio",
    "hip_below_knee_ratio",
    "max_trunk_lean_deg",
    "knee_symmetry_diff_deg",
    "ankle_drift_ratio",
    "completed_cycle",
    "rep_duration_s",
    "lower_body_visibility_rate",
)


def extract_squat_features(
    frames: list[PoseFrame],
    min_vis: float = 0.30,
    min_return_knee_angle_deg: float = 145.0,
) -> dict[str, float]:
    """Extract scale-invariant squat depth, alignment, and cycle features."""
    if not frames:
        return {name: math.nan for name in SQUAT_FEATURE_NAMES}

    ref_torso = estimate_reference_torso(frames, min_vis)
    timestamps = [f.timestamp_s for f in frames]
    clip_duration = max(0.0, timestamps[-1] - timestamps[0])

    avg_knee_angles: list[float] = []
    sym_diffs: list[float] = []
    hip_ys: list[float] = []
    hip_minus_knee_ys: list[float] = []
    trunk_leans: list[float] = []
    ankle_xs: list[float] = []
    lower_vis_count = 0

    for f in frames:
        lk, rk = knee_angles(f, min_vis)
        valid_ks = [k for k in (lk, rk) if not math.isnan(k)]
        if valid_ks:
            lower_vis_count += 1
            avg_knee_angles.append(float(np.mean(valid_ks)))
        else:
            avg_knee_angles.append(math.nan)

        if not math.isnan(lk) and not math.isnan(rk):
            sym_diffs.append(abs(lk - rk))

        hm = midpoint_if_valid(f, "left_hip", "right_hip", min_vis)
        km = midpoint_if_valid(f, "left_knee", "right_knee", min_vis)
        sm = midpoint_if_valid(f, "left_shoulder", "right_shoulder", min_vis)
        am = midpoint_if_valid(f, "left_ankle", "right_ankle", min_vis)

        if hm is not None and not math.isnan(ref_torso):
            hip_ys.append(float(hm[1]) / ref_torso)
        if hm is not None and km is not None and not math.isnan(ref_torso):
            # Image y grows downward -> positive means hip dropped BELOW knee level.
            hip_minus_knee_ys.append((float(hm[1]) - float(km[1])) / ref_torso)
        if hm is not None and sm is not None:
            trunk_leans.append(trunk_tilt_from_vertical_deg(sm, hm))
        if am is not None and not math.isnan(ref_torso):
            ankle_xs.append(float(am[0]) / ref_torso)
        else:
            la = get_joint(f, "left_ankle", min_vis)
            ra = get_joint(f, "right_ankle", min_vis)
            if (la is not None or ra is not None) and not math.isnan(ref_torso):
                pt = la if la is not None else ra
                ankle_xs.append(float(pt[0]) / ref_torso)

    valid_angle_idx = [i for i, a in enumerate(avg_knee_angles) if not math.isnan(a)]
    if valid_angle_idx:
        vals = [avg_knee_angles[i] for i in valid_angle_idx]
        min_idx_pos = int(np.argmin(vals))
        min_frame_idx = valid_angle_idx[min_idx_pos]
        min_knee = float(vals[min_idx_pos])

        edge_k = max(2, len(vals) // 6)
        start_knee = float(np.median(vals[:edge_k]))
        end_knee = float(np.median(vals[-edge_k:]))
        max_knee = float(np.percentile(vals, 90))
        knee_rom = max(0.0, max_knee - min_knee)

        # Standing -> bottom -> standing cycle check (uses YAML-synced return angle).
        went_down = (start_knee - min_knee) >= 20.0 or (max_knee - min_knee) >= 25.0
        came_up = (end_knee - min_knee) >= 20.0 and end_knee >= min_return_knee_angle_deg
        in_middle = 0 < min_frame_idx < len(avg_knee_angles) - 1
        completed_cycle = 1.0 if (went_down and came_up and in_middle) else 0.0
    else:
        min_knee = start_knee = end_knee = knee_rom = math.nan
        completed_cycle = 0.0

    hip_drop = (nan_safe(hip_ys, "p90") - nan_safe(hip_ys, "p10")) if hip_ys else math.nan
    ankle_drift = (nan_safe(ankle_xs, "p90") - nan_safe(ankle_xs, "p10")) if ankle_xs else math.nan

    return {
        "min_knee_angle_deg": min_knee,
        "start_knee_angle_deg": start_knee,
        "end_knee_angle_deg": end_knee,
        "knee_rom_deg": knee_rom,
        "hip_drop_ratio": hip_drop,
        "hip_below_knee_ratio": nan_safe(hip_minus_knee_ys, "p90"),
        "max_trunk_lean_deg": nan_safe(trunk_leans, "p90"),
        "knee_symmetry_diff_deg": nan_safe(sym_diffs, "median"),
        "ankle_drift_ratio": ankle_drift,
        "completed_cycle": completed_cycle,
        "rep_duration_s": clip_duration,
        "lower_body_visibility_rate": float(lower_vis_count) / len(frames),
    }
