"""Biomechanical feature extractor for Single Leg Stance (Tree Pose).

Core physical signal (Static Balance):
  1. Ankle elevation: |y_left_ankle - y_right_ankle| / leg_length
  2. Hold duration: longest continuous span where elevation >= threshold
  3. Postural sway: std of hip/shoulder midpoint x-position / torso_length
  4. Trunk tilt: deviation of hip->shoulder vector from vertical (degrees)
  5. Standing vs. raised knee angles (straight standing leg, bent raised leg)
"""

from __future__ import annotations

import math

from cactus_cv.features.geometry import (
    estimate_leg_length,
    estimate_reference_torso,
    get_joint,
    knee_angles,
    longest_true_run_seconds,
    midpoint_if_valid,
    nan_safe,
    trunk_tilt_from_vertical_deg,
)
from cactus_cv.schema import PoseFrame

STANCE_FEATURE_NAMES: tuple[str, ...] = (
    "hold_duration_s",
    "max_ankle_elevation_ratio",
    "mean_ankle_elevation_ratio",
    "p90_ankle_elevation_ratio",
    "fraction_elevated",
    "hip_sway_std_ratio",
    "shoulder_sway_std_ratio",
    "max_trunk_tilt_deg",
    "mean_trunk_tilt_deg",
    "standing_knee_angle_mean_deg",
    "raised_knee_angle_min_deg",
    "ankle_visibility_rate",
    "clip_duration_s",
)


def extract_stance_features(
    frames: list[PoseFrame],
    min_vis: float = 0.30,
    elevation_threshold_ratio: float = 0.12,
) -> dict[str, float]:
    """Extract scale-invariant balance features from a PoseFrame sequence."""
    if not frames:
        return {name: math.nan for name in STANCE_FEATURE_NAMES}

    ref_torso = estimate_reference_torso(frames, min_vis)
    ref_leg = estimate_leg_length(frames, min_vis)
    scale_leg = ref_leg if not math.isnan(ref_leg) else (ref_torso * 1.3 if not math.isnan(ref_torso) else math.nan)
    scale_torso = ref_torso if not math.isnan(ref_torso) else (ref_leg / 1.3 if not math.isnan(ref_leg) else math.nan)

    timestamps = [f.timestamp_s for f in frames]
    clip_duration = max(0.0, timestamps[-1] - timestamps[0])

    elev_ratios: list[float] = []
    elevated_mask: list[bool] = []
    hip_xs: list[float] = []
    shoulder_xs: list[float] = []
    trunk_tilts: list[float] = []
    standing_knees_all: list[float] = []
    raised_knees_all: list[float] = []
    standing_knees_elev: list[float] = []
    raised_knees_elev: list[float] = []
    both_ankles_vis = 0

    for f in frames:
        la = get_joint(f, "left_ankle", min_vis)
        ra = get_joint(f, "right_ankle", min_vis)
        is_elevated = False

        if la is not None and ra is not None:
            both_ankles_vis += 1
            if not math.isnan(scale_leg):
                ratio = abs(float(la[1]) - float(ra[1])) / scale_leg
                elev_ratios.append(ratio)
                is_elevated = ratio >= elevation_threshold_ratio

                # Image y grows downward -> larger y means LOWER (standing) foot.
                lk, rk = knee_angles(f, min_vis)
                sk, rsk = (lk, rk) if la[1] > ra[1] else (rk, lk)
                standing_knees_all.append(sk)
                raised_knees_all.append(rsk)
                if is_elevated:
                    standing_knees_elev.append(sk)
                    raised_knees_elev.append(rsk)
        elevated_mask.append(is_elevated)

        hm = midpoint_if_valid(f, "left_hip", "right_hip", min_vis)
        sm = midpoint_if_valid(f, "left_shoulder", "right_shoulder", min_vis)
        if hm is not None and not math.isnan(scale_torso):
            hip_xs.append(float(hm[0]) / scale_torso)
        if sm is not None and not math.isnan(scale_torso):
            shoulder_xs.append(float(sm[0]) / scale_torso)
        if hm is not None and sm is not None:
            trunk_tilts.append(trunk_tilt_from_vertical_deg(sm, hm))

    standing_knees = standing_knees_elev if len(standing_knees_elev) >= 3 else standing_knees_all
    raised_knees = raised_knees_elev if len(raised_knees_elev) >= 3 else raised_knees_all

    hold_duration = longest_true_run_seconds(elevated_mask, timestamps)
    # Compute sway specifically during elevated frames when available (less noise
    # from walking into the camera frame at the start).
    elev_hip_xs = [
        float(hm[0]) / scale_torso
        for f, on in zip(frames, elevated_mask)
        if on
        and not math.isnan(scale_torso)
        and (hm := midpoint_if_valid(f, "left_hip", "right_hip", min_vis)) is not None
    ]
    sway_hip_vals = elev_hip_xs if len(elev_hip_xs) >= 5 else hip_xs

    valid_elev_count = len(elev_ratios)
    frac_elevated = (
        float(sum(elevated_mask)) / valid_elev_count if valid_elev_count > 0 else 0.0
    )

    return {
        "hold_duration_s": hold_duration,
        "max_ankle_elevation_ratio": nan_safe(elev_ratios, "max"),
        "mean_ankle_elevation_ratio": nan_safe(elev_ratios, "mean"),
        "p90_ankle_elevation_ratio": nan_safe(elev_ratios, "p90"),
        "fraction_elevated": min(1.0, frac_elevated),
        "hip_sway_std_ratio": nan_safe(sway_hip_vals, "std"),
        "shoulder_sway_std_ratio": nan_safe(shoulder_xs, "std"),
        "max_trunk_tilt_deg": nan_safe(trunk_tilts, "p90"),
        "mean_trunk_tilt_deg": nan_safe(trunk_tilts, "mean"),
        "standing_knee_angle_mean_deg": nan_safe(standing_knees, "mean"),
        "raised_knee_angle_min_deg": nan_safe(raised_knees, "p10"),
        "ankle_visibility_rate": float(both_ankles_vis) / len(frames),
        "clip_duration_s": clip_duration,
    }
