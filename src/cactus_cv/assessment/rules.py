"""Transparent, specialist-aligned biomechanical rules & V1.0 scoring (0–100).

V1.0 Design:
  1. **Every YAML threshold is wired directly** — zero dead config keys.
  2. **No silent free points on missing data:** When a sub-metric is ``NaN``,
     weights re-normalize across observed metrics while ``data_quality_score``
     and ``reliability`` (``high | medium | low``) drop transparently.
  3. **Explicit hard constraints:** Mandatory completion requirements (target
     hold duration, full squat cycle & depth, minimum jump flight & sync) are
     checked separately so ML similarity probabilities can NEVER override them.

NOTE: All numeric thresholds are loaded from ``configs/exercises.yaml`` and
marked as ``engineering_thresholds_unvalidated`` pending pediatric PT approval.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/exercises.yaml")


def load_exercise_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {"exercises": {}}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {"exercises": {}}


def _round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out[k] = float("nan")
        else:
            out[k] = round(float(v), 3)
    return out


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def _is_valid(val: float | None) -> bool:
    return val is not None and not math.isnan(float(val)) and not math.isinf(float(val))


def _linear_score(value: float, low_zero: float, high_full: float) -> float:
    """Map ``value`` linearly to [0, 100]; handles both increasing and decreasing targets."""
    if not _is_valid(value):
        return 0.0
    if abs(high_full - low_zero) < 1e-6:
        return 100.0 if value >= high_full else 0.0
    ratio = (value - low_zero) / (high_full - low_zero)
    return _clamp_score(ratio * 100.0)


def _weighted_observed_score(items: list[tuple[float, float | None]]) -> float:
    """Compute weighted average strictly across observed (non-None) sub-scores."""
    obs = [(w, s) for w, s in items if s is not None]
    if not obs:
        return 0.0
    w_sum = sum(w for w, _ in obs)
    return _clamp_score(sum(w * s for w, s in obs) / max(w_sum, 1e-6))


def _compute_data_quality(
    vis_rate: float | None,
    observed_count: int,
    total_count: int,
) -> tuple[float, str]:
    """Return ``(data_quality_score_0_100, reliability_label)``."""
    vis_comp = float(vis_rate) if _is_valid(vis_rate) else 0.0
    vis_comp = max(0.0, min(1.0, vis_comp))
    feat_comp = observed_count / max(total_count, 1)
    dq = round(100.0 * (0.60 * vis_comp + 0.40 * feat_comp), 1)
    if dq >= 80.0:
        rel = "high"
    elif dq >= 55.0:
        rel = "medium"
    else:
        rel = "low"
    return dq, rel


def _hard_flags(cfg: dict[str, Any] | None) -> dict[str, bool]:
    hc = (cfg or {}).get("assessment", {}).get("hard_constraints", {})
    return {
        "stance": bool(hc.get("enforce_stance_hold", True)),
        "squat": bool(hc.get("enforce_squat_cycle", True)),
        "jump": bool(hc.get("enforce_jump_flight", True)),
    }


def verify_exercise_rules(
    exercise: str,
    features: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Rule-based Gate 1 check: is the target exercise actually being attempted?"""
    ex_cfg = (cfg or {}).get("exercises", {}).get(exercise, {}).get("verification", {})

    if exercise == "single_leg_stance":
        min_elev = float(ex_cfg.get("min_ankle_elevation_ratio", 0.08))
        min_frac = float(ex_cfg.get("min_fraction_elevated", 0.20))
        max_elev = features.get("max_ankle_elevation_ratio", math.nan)
        frac = features.get("fraction_elevated", 0.0)
        if _is_valid(max_elev) and max_elev >= min_elev and frac >= min_frac:
            return True, "Single-leg lift detected."
        return False, "Neither foot appeared lifted clearly off the floor."

    if exercise == "squat":
        min_rom = float(ex_cfg.get("min_knee_rom_deg", 20.0))
        max_min_k = float(ex_cfg.get("max_min_knee_angle_deg", 150.0))
        rom = features.get("knee_rom_deg", math.nan)
        min_k = features.get("min_knee_angle_deg", math.nan)
        if _is_valid(rom) and rom >= min_rom and _is_valid(min_k) and min_k <= max_min_k:
            return True, "Knee-bending squat motion detected."
        return False, "No clear knee bend detected for a squat."

    if exercise == "jump_in_place":
        min_h = float(ex_cfg.get("min_norm_ankle_height", 0.06))
        min_vel = float(ex_cfg.get("min_peak_upward_vel_ratio", 0.40))
        h = features.get("norm_jump_height_ankles", math.nan)
        hip_h = features.get("norm_jump_height_hips", math.nan)
        vel = features.get("peak_upward_vel_ratio", math.nan)
        height_ok = (_is_valid(h) and h >= min_h) or (_is_valid(hip_h) and hip_h >= min_h)
        if height_ok and (not _is_valid(vel) or vel >= min_vel):
            return True, "Upward jump motion detected."
        return False, "No clear upward jump motion detected."

    raise ValueError(f"Unsupported exercise: {exercise}")


def score_single_leg_stance_detailed(
    features: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, float, list[str], bool, list[str], float, str]:
    th = (cfg or {}).get("exercises", {}).get("single_leg_stance", {}).get("thresholds", {})
    target_hold = float(th.get("target_hold_duration_s", 3.0))
    max_sway = float(th.get("max_hip_sway_ratio", 0.18))
    max_tilt = float(th.get("max_trunk_tilt_deg", 20.0))
    min_stand_knee = float(th.get("min_standing_knee_angle_deg", 145.0))
    min_elev = float(th.get("ankle_elevation_ratio_min", 0.12))

    hold = features.get("hold_duration_s", 0.0)
    sway = features.get("hip_sway_std_ratio", math.nan)
    tilt = features.get("max_trunk_tilt_deg", math.nan)
    elev = features.get("max_ankle_elevation_ratio", math.nan)
    stand_knee = features.get("standing_knee_angle_mean_deg", math.nan)
    vis_rate = features.get("ankle_visibility_rate", math.nan)

    hold_s = _linear_score(hold, 0.0, target_hold) if _is_valid(hold) else 0.0
    sway_s = _linear_score(sway, max_sway * 2.0, max_sway * 0.5) if _is_valid(sway) else None
    tilt_s = _linear_score(tilt, max_tilt * 2.0, 5.0) if _is_valid(tilt) else None
    knee_s = _linear_score(stand_knee, 120.0, 168.0) if _is_valid(stand_knee) else None

    components = [(0.45, hold_s), (0.25, sway_s), (0.20, tilt_s), (0.10, knee_s)]
    observed = sum(1 for _, s in components if s is not None)
    dq, rel = _compute_data_quality(vis_rate, observed, len(components))
    total = _weighted_observed_score(components)

    failed_constraints: list[str] = []
    enforce = _hard_flags(cfg)["stance"]
    if enforce and (not _is_valid(hold) or hold < target_hold):
        failed_constraints.append(f"Hold duration {hold:.2f} s < required {target_hold:.1f} s.")
    if enforce and _is_valid(vis_rate) and vis_rate < 0.40:
        failed_constraints.append(f"Ankle visibility too low ({vis_rate * 100:.0f}% < 40%).")
    hard_ok = len(failed_constraints) == 0

    feedback: list[str] = []
    if not _is_valid(hold) or hold < target_hold:
        feedback.append(f"Hold ended after {hold:.1f} s (target: {target_hold:.1f} s).")
    else:
        feedback.append(f"Great balance hold: {hold:.1f} s (met target of {target_hold:.1f} s).")
    if _is_valid(elev) and elev < min_elev:
        feedback.append("Try lifting the raised foot a bit higher off the floor.")
    if _is_valid(sway) and sway > max_sway:
        feedback.append(f"Hip sway was noticeable ({sway:.2f} torso widths); try keeping hips centered.")
    if _is_valid(tilt) and tilt > max_tilt:
        feedback.append(f"Upper body leaned sideways ({tilt:.0f}°); keep the torso upright.")
    if _is_valid(stand_knee) and stand_knee < min_stand_knee:
        feedback.append(f"Standing knee bent ({stand_knee:.0f}°); try keeping the standing leg straight.")
    if rel == "low":
        feedback.append("Low landmark visibility reduced measurement reliability; adjust lighting/framing.")

    is_correct = hard_ok and (not _is_valid(tilt) or tilt <= max_tilt * 1.25) and total >= 65.0
    if not hard_ok:
        total = min(total, 59.0)
    return is_correct, total, feedback, hard_ok, failed_constraints, dq, rel


def score_squat_detailed(
    features: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, float, list[str], bool, list[str], float, str]:
    th = (cfg or {}).get("exercises", {}).get("squat", {}).get("thresholds", {})
    target_depth = float(th.get("target_min_knee_angle_deg", 110.0))
    shallow_angle = float(th.get("shallow_knee_angle_deg", 130.0))
    min_rom = float(th.get("min_knee_rom_deg", 35.0))
    min_hip_drop = float(th.get("min_hip_drop_ratio", 0.20))
    max_lean = float(th.get("max_trunk_lean_deg", 45.0))
    max_sym_diff = float(th.get("max_knee_symmetry_diff_deg", 20.0))

    min_knee = features.get("min_knee_angle_deg", math.nan)
    rom = features.get("knee_rom_deg", math.nan)
    hip_drop = features.get("hip_drop_ratio", math.nan)
    lean = features.get("max_trunk_lean_deg", math.nan)
    sym = features.get("knee_symmetry_diff_deg", math.nan)
    completed = features.get("completed_cycle", 0.0) >= 0.5
    vis_rate = features.get("lower_body_visibility_rate", math.nan)

    depth_s = _linear_score(min_knee, 160.0, target_depth) if _is_valid(min_knee) else None
    drop_s = _linear_score(hip_drop, 0.0, max(min_hip_drop * 2.0, 0.40)) if _is_valid(hip_drop) else None
    lean_s = _linear_score(lean, max_lean * 1.7, 15.0) if _is_valid(lean) else None
    sym_s = _linear_score(sym, max_sym_diff * 2.0, 5.0) if _is_valid(sym) else None
    cycle_s = 100.0 if completed else 35.0

    components = [(0.35, depth_s), (0.15, drop_s), (0.20, lean_s), (0.15, sym_s), (0.15, cycle_s)]
    observed = sum(1 for _, s in components if s is not None)
    dq, rel = _compute_data_quality(vis_rate, observed, len(components))
    total = _weighted_observed_score(components)

    failed_constraints: list[str] = []
    enforce = _hard_flags(cfg)["squat"]
    if enforce:
        if not completed:
            failed_constraints.append("Squat cycle incomplete (did not return to standing).")
        if not _is_valid(min_knee) or min_knee > shallow_angle:
            failed_constraints.append(f"Insufficient squat depth (min knee > {shallow_angle:.0f}°).")
        if _is_valid(rom) and rom < min_rom:
            failed_constraints.append(f"Knee range of motion {rom:.0f}° < minimum {min_rom:.0f}°.")
    hard_ok = len(failed_constraints) == 0

    feedback: list[str] = []
    if not _is_valid(min_knee):
        feedback.append("Could not measure knee angle clearly — try a ~45° side camera view.")
    elif min_knee <= target_depth:
        feedback.append(f"Good squat depth (minimum knee angle: {min_knee:.0f}°).")
    elif min_knee <= shallow_angle:
        feedback.append(f"Moderate squat depth ({min_knee:.0f}°); bend slightly deeper toward {target_depth:.0f}°.")
    else:
        feedback.append(f"Squat was shallow (minimum knee angle stayed at {min_knee:.0f}°).")

    if _is_valid(hip_drop) and hip_drop < min_hip_drop:
        feedback.append(f"Hip drop was small ({hip_drop:.2f} torso lengths; target >= {min_hip_drop:.2f}).")
    if _is_valid(lean) and lean > max_lean:
        feedback.append(f"Torso leaned forward strongly ({lean:.0f}°); keep chest lifted.")
    if _is_valid(sym) and sym > max_sym_diff:
        feedback.append(f"Left/right knee bend differed by {sym:.0f}°; distribute weight evenly.")
    if not completed:
        feedback.append("Finish by returning all the way back to a standing position.")
    if rel == "low":
        feedback.append("Low lower-body visibility reduced reliability; reposition to a ~45° view.")

    is_correct = hard_ok and total >= 65.0
    if not hard_ok:
        total = min(total, 59.0)
    return is_correct, total, feedback, hard_ok, failed_constraints, dq, rel


def score_jump_in_place_detailed(
    features: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, float, list[str], bool, list[str], float, str]:
    th = (cfg or {}).get("exercises", {}).get("jump_in_place", {}).get("thresholds", {})
    min_flight = float(th.get("min_flight_time_s", 0.15))
    min_ankle_h = float(th.get("min_norm_ankle_height", 0.12))
    min_hip_h = float(th.get("min_norm_hip_height", 0.08))
    max_sync = float(th.get("max_takeoff_sync_diff_s", 0.12))
    max_drift = float(th.get("max_horizontal_drift_ratio", 0.45))
    max_sway = float(th.get("max_landing_sway_ratio", 0.25))

    flight = features.get("flight_time_s", 0.0)
    ankle_h = features.get("norm_jump_height_ankles", math.nan)
    hip_h = features.get("norm_jump_height_hips", math.nan)
    sync = features.get("takeoff_sync_diff_s", math.nan)
    drift = features.get("horizontal_drift_ratio", math.nan)
    land_sway = features.get("landing_sway_ratio", math.nan)
    vis_rate = features.get("lower_body_visibility_rate", math.nan)

    flight_s = _linear_score(flight, 0.0, max(min_flight * 1.5, 0.25)) if _is_valid(flight) else 0.0
    height_s = _linear_score(ankle_h, 0.0, max(min_ankle_h * 2.0, 0.25)) if _is_valid(ankle_h) else None
    hip_s = _linear_score(hip_h, 0.0, max(min_hip_h * 2.0, 0.18)) if _is_valid(hip_h) else None
    sync_s = _linear_score(sync, max_sync * 2.5, 0.0) if _is_valid(sync) else None
    drift_s = _linear_score(drift, max_drift * 2.5, 0.05) if _is_valid(drift) else None
    sway_s = _linear_score(land_sway, max_sway * 2.5, 0.03) if _is_valid(land_sway) else None

    components = [
        (0.30, flight_s),
        (0.20, height_s),
        (0.10, hip_s),
        (0.15, sync_s),
        (0.15, drift_s),
        (0.10, sway_s),
    ]
    observed = sum(1 for _, s in components if s is not None)
    dq, rel = _compute_data_quality(vis_rate, observed, len(components))
    total = _weighted_observed_score(components)

    failed_constraints: list[str] = []
    enforce = _hard_flags(cfg)["jump"]
    if enforce:
        if not _is_valid(flight) or flight < min_flight:
            failed_constraints.append(f"Flight time {flight:.2f} s < required {min_flight:.2f} s.")
        if _is_valid(sync) and sync > max_sync * 1.5:
            failed_constraints.append(f"Takeoff was asynchronous ({sync:.2f} s apart; hop detected).")
    hard_ok = len(failed_constraints) == 0

    feedback: list[str] = []
    if not _is_valid(flight) or flight < min_flight * 0.5:
        feedback.append("Both feet did not stay airborne long enough to confirm a jump.")
    elif flight < min_flight:
        feedback.append(f"Short flight time ({flight:.2f} s; target: {min_flight:.2f} s).")
    else:
        feedback.append(f"Clear jump flight time: {flight:.2f} s.")

    if _is_valid(sync) and sync > max_sync:
        feedback.append(f"Feet took off {sync:.2f} s apart; try jumping with both feet together.")
    if _is_valid(drift) and drift > max_drift:
        feedback.append(f"Landed away from the starting spot (drift: {drift:.2f} torso widths).")
    if _is_valid(land_sway) and land_sway > max_sway:
        feedback.append(f"Landing balance was unsteady (sway: {land_sway:.2f} torso widths).")
    if _is_valid(ankle_h) and ankle_h < min_ankle_h:
        feedback.append("Ankles rose only slightly above the floor baseline.")
    if _is_valid(hip_h) and hip_h < min_hip_h:
        feedback.append("Hips showed minimal vertical lift during the jump.")
    if rel == "low":
        feedback.append("Low lower-body visibility reduced jump measurement reliability.")

    is_correct = hard_ok and total >= 65.0
    if not hard_ok:
        total = min(total, 59.0)
    return is_correct, total, feedback, hard_ok, failed_constraints, dq, rel


# Backwards-compatible 3-tuple helpers
def score_single_leg_stance(features: dict[str, float], cfg: dict[str, Any] | None = None) -> tuple[bool, float, list[str]]:
    ok, score, fb, *_ = score_single_leg_stance_detailed(features, cfg)
    return ok, score, fb


def score_squat(features: dict[str, float], cfg: dict[str, Any] | None = None) -> tuple[bool, float, list[str]]:
    ok, score, fb, *_ = score_squat_detailed(features, cfg)
    return ok, score, fb


def score_jump_in_place(features: dict[str, float], cfg: dict[str, Any] | None = None) -> tuple[bool, float, list[str]]:
    ok, score, fb, *_ = score_jump_in_place_detailed(features, cfg)
    return ok, score, fb


def assess_by_rules_detailed(
    exercise: str,
    features: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, float, dict[str, float], list[str], bool, list[str], float, str]:
    clean_metrics = _round_metrics(features)
    if exercise == "single_leg_stance":
        ok, score, fb, hard_ok, failed, dq, rel = score_single_leg_stance_detailed(features, cfg)
        return ok, score, clean_metrics, fb, hard_ok, failed, dq, rel
    if exercise == "squat":
        ok, score, fb, hard_ok, failed, dq, rel = score_squat_detailed(features, cfg)
        return ok, score, clean_metrics, fb, hard_ok, failed, dq, rel
    if exercise == "jump_in_place":
        ok, score, fb, hard_ok, failed, dq, rel = score_jump_in_place_detailed(features, cfg)
        return ok, score, clean_metrics, fb, hard_ok, failed, dq, rel
    raise ValueError(f"Unsupported exercise: {exercise}")


def assess_by_rules(
    exercise: str,
    features: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, float, dict[str, float], list[str]]:
    """Run exercise-specific biomechanical rules and return rounded metrics."""
    ok, score, metrics, fb, *_ = assess_by_rules_detailed(exercise, features, cfg)
    return ok, score, metrics, fb
