"""Core 2D vector geometry and scale-normalization helpers for biomechanics.

WHY SCALE INVARIANCE MATTERS:
  In Phase 2 EDA we saw MMASD Tree Pose coordinates around 640x360, MMASD Squat
  around 1280x960, and K-DST around 1920x1080 — plus children vary in height!
  Raw pixel distances ("hip moved 40 pixels") break immediately across cameras
  and ages. Dividing every distance by torso length (or standing leg length)
  produces dimensionless ratios that generalize across resolutions and heights.
"""

from __future__ import annotations

import math

import numpy as np

from cactus_cv.schema import JOINT_INDEX, PoseFrame


def compute_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ∠ABC in degrees using the vector dot product.

    Formula:
        cos(theta) = ((a - b) · (c - b)) / (||a - b|| * ||c - b||)
        theta      = arccos(clip(cos(theta), -1, 1))

    Returns ``math.nan`` if either limb segment is degenerate (length ~ 0).
    """
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return math.nan
    cos_theta = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def trunk_tilt_from_vertical_deg(shoulder_mid: np.ndarray, hip_mid: np.ndarray) -> float:
    """Angle in degrees between the torso vector (hip -> shoulder) and straight up.

    Remember: in image coordinates, straight UP is (0, -1) because y grows downward.
    0° means perfectly upright; 45° means leaning forward/sideways at 45°.
    """
    torso = shoulder_mid - hip_mid
    norm = float(np.linalg.norm(torso))
    if norm < 1e-6:
        return math.nan
    up = np.array([0.0, -1.0], dtype=np.float32)
    cos_theta = float(np.dot(torso, up) / norm)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def get_joint(frame: PoseFrame, name: str, min_vis: float = 0.30) -> np.ndarray | None:
    """Return (x, y) if joint visibility >= min_vis, else None."""
    idx = JOINT_INDEX[name]
    if frame.visibility[idx] < min_vis:
        return None
    return frame.coords[idx]


def midpoint_if_valid(
    frame: PoseFrame,
    name_a: str,
    name_b: str,
    min_vis: float = 0.30,
) -> np.ndarray | None:
    """Return midpoint of two joints if both are visible, else None."""
    pa = get_joint(frame, name_a, min_vis)
    pb = get_joint(frame, name_b, min_vis)
    if pa is None or pb is None:
        return None
    return 0.5 * (pa + pb)


def torso_length(frame: PoseFrame, min_vis: float = 0.30) -> float:
    """Distance between shoulder midpoint and hip midpoint in pixels (or NaN)."""
    sm = midpoint_if_valid(frame, "left_shoulder", "right_shoulder", min_vis)
    hm = midpoint_if_valid(frame, "left_hip", "right_hip", min_vis)
    if sm is None or hm is None:
        return math.nan
    dist = float(np.linalg.norm(sm - hm))
    return dist if dist > 1e-3 else math.nan


def estimate_reference_torso(frames: list[PoseFrame], min_vis: float = 0.30) -> float:
    """Robust median torso length across a sequence (handles brief occlusions)."""
    lengths = [torso_length(f, min_vis) for f in frames]
    valid = [v for v in lengths if not math.isnan(v) and v > 1.0]
    if not valid:
        return math.nan
    return float(np.median(valid))


def knee_angles(frame: PoseFrame, min_vis: float = 0.30) -> tuple[float, float]:
    """Return ``(left_knee_angle_deg, right_knee_angle_deg)`` (180° = straight)."""
    def _one(hip: str, knee: str, ankle: str) -> float:
        h = get_joint(frame, hip, min_vis)
        k = get_joint(frame, knee, min_vis)
        a = get_joint(frame, ankle, min_vis)
        if h is None or k is None or a is None:
            return math.nan
        return compute_angle_deg(h, k, a)

    return (
        _one("left_hip", "left_knee", "left_ankle"),
        _one("right_hip", "right_knee", "right_ankle"),
    )


def estimate_leg_length(frames: list[PoseFrame], min_vis: float = 0.30) -> float:
    """Robust median hip-to-ankle distance (pixels) across visible frames."""
    dists: list[float] = []
    for f in frames:
        for side in ("left", "right"):
            h = get_joint(f, f"{side}_hip", min_vis)
            a = get_joint(f, f"{side}_ankle", min_vis)
            if h is not None and a is not None:
                d = float(np.linalg.norm(h - a))
                if d > 1.0:
                    dists.append(d)
    if not dists:
        return math.nan
    return float(np.median(dists))


def nan_safe(values: list[float] | np.ndarray, fn: str = "mean") -> float:
    """Compute summary stat ignoring NaNs; returns ``math.nan`` if all values are NaN."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return math.nan
    if fn == "mean":
        return float(np.mean(arr))
    if fn == "std":
        return float(np.std(arr))
    if fn == "min":
        return float(np.min(arr))
    if fn == "max":
        return float(np.max(arr))
    if fn == "median":
        return float(np.median(arr))
    if fn == "p10":
        return float(np.percentile(arr, 10))
    if fn == "p90":
        return float(np.percentile(arr, 90))
    raise ValueError(f"Unknown reduction fn: {fn}")


def longest_true_run_seconds(
    mask: list[bool],
    timestamps: list[float],
    max_gap_frames: int = 2,
) -> float:
    """Longest continuous duration (in seconds) where ``mask`` is True.

    Bridges short transient False gaps of up to ``max_gap_frames`` inside a
    true run (preventing a 1-frame landmark glitch from splitting a hold), and
    computes consistent start-to-last-True durations for both mid-clip and
    end-of-clip runs.
    """
    if not mask or len(mask) != len(timestamps):
        return 0.0

    # Bridge short interior gaps without extending leading/trailing False runs.
    bridged = list(mask)
    n = len(bridged)
    i = 0
    while i < n:
        if not bridged[i]:
            j = i
            while j < n and not bridged[j]:
                j += 1
            gap_len = j - i
            if i > 0 and j < n and gap_len <= max_gap_frames:
                for k in range(i, j):
                    bridged[k] = True
            i = j
        else:
            i += 1

    best = 0.0
    run_start_t: float | None = None
    last_true_t: float | None = None
    for is_on, t in zip(bridged, timestamps):
        if is_on:
            if run_start_t is None:
                run_start_t = t
            last_true_t = t
        elif run_start_t is not None and last_true_t is not None:
            best = max(best, last_true_t - run_start_t)
            run_start_t = None
            last_true_t = None
    if run_start_t is not None and last_true_t is not None:
        best = max(best, last_true_t - run_start_t)
    return float(best)
