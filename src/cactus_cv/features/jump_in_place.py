"""Biomechanical feature extractor for Jump in Place.

Core physical signal (Dynamic Ballistic Task):
  1. Standing baseline: median ankle & hip y in the initial calm segment
     (remember: image y grows DOWNWARD, so jumping UP makes y SMALLER!).
  2. Flight phase: frames where BOTH ankles rise cleanly above baseline
  3. Normalized jump height: max upward displacement / torso length
  4. Takeoff synchronization: |t_left_takeoff - t_right_takeoff| (distinguishes
     true two-foot jump from a one-foot hop!)
  5. Horizontal drift: |x_landing - x_takeoff| / torso length ("in place" check)
  6. Countermovement knee bend before takeoff & landing sway after touchdown
"""

from __future__ import annotations

import math

import numpy as np

from cactus_cv.features.geometry import (
    estimate_reference_torso,
    get_joint,
    knee_angles,
    longest_true_run_seconds,
    midpoint_if_valid,
    nan_safe,
)
from cactus_cv.schema import PoseFrame

JUMP_FEATURE_NAMES: tuple[str, ...] = (
    "flight_time_s",
    "norm_jump_height_ankles",
    "norm_jump_height_hips",
    "takeoff_sync_diff_s",
    "horizontal_drift_ratio",
    "countermovement_min_knee_deg",
    "landing_sway_ratio",
    "peak_upward_vel_ratio",
    "both_feet_airborne_ratio",
    "lower_body_visibility_rate",
    "clip_duration_s",
)


def extract_jump_features(
    frames: list[PoseFrame],
    min_vis: float = 0.30,
    airborne_height_ratio: float = 0.08,
) -> dict[str, float]:
    """Extract scale-invariant jump height, flight-time, sync, and drift features."""
    if not frames:
        return {name: math.nan for name in JUMP_FEATURE_NAMES}

    ref_torso = estimate_reference_torso(frames, min_vis)
    timestamps = [f.timestamp_s for f in frames]
    clip_duration = max(0.0, timestamps[-1] - timestamps[0])

    la_ys: list[float] = []
    ra_ys: list[float] = []
    hip_ys: list[float] = []
    hip_xs: list[float] = []
    knee_mins: list[float] = []
    vis_count = 0

    for f in frames:
        la = get_joint(f, "left_ankle", min_vis)
        ra = get_joint(f, "right_ankle", min_vis)
        hm = midpoint_if_valid(f, "left_hip", "right_hip", min_vis)
        lk, rk = knee_angles(f, min_vis)

        la_ys.append(float(la[1]) if la is not None else math.nan)
        ra_ys.append(float(ra[1]) if ra is not None else math.nan)
        hip_ys.append(float(hm[1]) if hm is not None else math.nan)
        hip_xs.append(float(hm[0]) if hm is not None else math.nan)
        valid_k = [k for k in (lk, rk) if not math.isnan(k)]
        knee_mins.append(float(np.mean(valid_k)) if valid_k else math.nan)

        if la is not None and ra is not None and hm is not None:
            vis_count += 1

    if math.isnan(ref_torso) or vis_count < 3:
        out = {name: math.nan for name in JUMP_FEATURE_NAMES}
        out["lower_body_visibility_rate"] = float(vis_count) / len(frames)
        out["clip_duration_s"] = clip_duration
        return out

    # Linearly detrended standing floor baseline (start median -> end median)
    # prevents slight forward/backward camera distance shifts from inflating
    # flight_time_s above 1.0 s while staying identical for stationary in-place jumps.
    n = len(frames)
    edge_k = max(2, min(6, int(round(n * 0.15))))

    def _detrended_disp(ys: list[float]) -> list[float]:
        valid_vals = [y for y in ys if not math.isnan(y)]
        if not valid_vals:
            return [math.nan] * n
        start_med = nan_safe(ys[:edge_k], "median")
        end_med = nan_safe(ys[-edge_k:], "median")
        p75 = float(np.percentile(valid_vals, 75))
        if math.isnan(start_med):
            start_med = p75
        if math.isnan(end_med):
            end_med = p75
        if n < 12:
            return [(max(start_med, p75) - y) / ref_torso if not math.isnan(y) else math.nan for y in ys]
        out_d: list[float] = []
        denom = max(n - 1, 1)
        for i, y in enumerate(ys):
            if math.isnan(y):
                out_d.append(math.nan)
            else:
                alpha = i / denom
                floor_i = start_med * (1.0 - alpha) + end_med * alpha
                out_d.append((floor_i - y) / ref_torso)
        return out_d

    # Upward displacement (positive == UP) normalized by torso length.
    la_disp = _detrended_disp(la_ys)
    ra_disp = _detrended_disp(ra_ys)
    hip_disp = _detrended_disp(hip_ys)

    left_air = [not math.isnan(d) and d >= airborne_height_ratio for d in la_disp]
    right_air = [not math.isnan(d) and d >= airborne_height_ratio for d in ra_disp]
    both_air = [l and r for l, r in zip(left_air, right_air)]

    flight_time_s = longest_true_run_seconds(both_air, timestamps, max_gap_frames=1)
    # Physical sanity note: cap obviously impossible single-jump artifacts only via metadata warning;
    # keep raw flight_time_s truthful in measurements.
    min_disp_both = [
        min(l, r) if (not math.isnan(l) and not math.isnan(r)) else math.nan
        for l, r in zip(la_disp, ra_disp)
    ]
    norm_jump_ankles = max(0.0, nan_safe(min_disp_both, "max")) if any(not math.isnan(v) for v in min_disp_both) else math.nan
    norm_jump_hips = max(0.0, nan_safe(hip_disp, "max")) if any(not math.isnan(v) for v in hip_disp) else math.nan

    # Takeoff synchronization between left and right foot.
    first_left_idx = next((i for i, v in enumerate(left_air) if v), None)
    first_right_idx = next((i for i, v in enumerate(right_air) if v), None)
    if first_left_idx is not None and first_right_idx is not None:
        takeoff_sync_diff = abs(timestamps[first_left_idx] - timestamps[first_right_idx])
    else:
        takeoff_sync_diff = math.nan

    # Horizontal drift & post-landing sway.
    valid_hx = [(i, x) for i, x in enumerate(hip_xs) if not math.isnan(x)]
    if len(valid_hx) >= 2:
        air_indices = [i for i, v in enumerate(both_air) if v]
        if air_indices:
            start_i = max(0, air_indices[0] - 2)
            end_i = min(len(hip_xs) - 1, air_indices[-1] + 2)
            x_takeoff = hip_xs[start_i]
            x_landing = hip_xs[end_i]
            if not math.isnan(x_takeoff) and not math.isnan(x_landing):
                horiz_drift = abs(x_landing - x_takeoff) / ref_torso
            else:
                horiz_drift = (max(x for _, x in valid_hx) - min(x for _, x in valid_hx)) / ref_torso
            post_xs = [x for x in hip_xs[end_i:] if not math.isnan(x)]
            landing_sway = (float(np.std(post_xs)) / ref_torso) if len(post_xs) >= 3 else math.nan
        else:
            xs_only = [x for _, x in valid_hx]
            horiz_drift = (float(np.percentile(xs_only, 95)) - float(np.percentile(xs_only, 5))) / ref_torso
            landing_sway = float(np.std(xs_only)) / ref_torso
    else:
        horiz_drift = math.nan
        landing_sway = math.nan

    # Peak upward hip velocity (torso lengths / second).
    vels: list[float] = []
    for i in range(1, len(hip_disp)):
        dt = timestamps[i] - timestamps[i - 1]
        if dt > 1e-4 and not math.isnan(hip_disp[i]) and not math.isnan(hip_disp[i - 1]):
            vels.append((hip_disp[i] - hip_disp[i - 1]) / dt)
    clean_vels = [v for v in vels if not math.isnan(v)]
    peak_upward_vel = float(np.percentile(clean_vels, 95)) if clean_vels else math.nan

    # Countermovement knee flexion before the jump peak.
    if any(not math.isnan(v) for v in hip_disp):
        peak_idx = int(np.nanargmax(np.asarray(hip_disp, dtype=np.float64)))
        pre_knees = knee_mins[: max(1, peak_idx)]
        counter_knee = nan_safe(pre_knees, "p10")
    else:
        counter_knee = nan_safe(knee_mins, "p10")

    return {
        "flight_time_s": flight_time_s,
        "norm_jump_height_ankles": norm_jump_ankles,
        "norm_jump_height_hips": norm_jump_hips,
        "takeoff_sync_diff_s": takeoff_sync_diff,
        "horizontal_drift_ratio": horiz_drift,
        "countermovement_min_knee_deg": counter_knee,
        "landing_sway_ratio": landing_sway,
        "peak_upward_vel_ratio": peak_upward_vel,
        "both_feet_airborne_ratio": float(sum(both_air)) / len(frames),
        "lower_body_visibility_rate": float(vis_count) / len(frames),
        "clip_duration_s": clip_duration,
    }
