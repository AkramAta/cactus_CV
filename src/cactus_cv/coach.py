"""Interactive real-time positioning coach, form cues, and auto-start state machine.

Gives immediate, calm, human-friendly feedback BEFORE and DURING every exercise:
  - Framing: "Move closer", "Step back so both feet are visible", "Step slightly right"
  - Orientation: "Turn slightly left to face the camera", "Turn ~45° sideways for Squat"
  - Live form cues: "Lift one foot higher", "Hold steady! 2.1 s / 3.0 s", "Bend deeper"
  - Hands-free countdown: ALIGNING -> READY_LOCK (1.5s) -> COUNTDOWN (3..2..1) -> RECORDING
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from cactus_cv.features.geometry import (
    estimate_leg_length,
    get_joint,
    knee_angles,
    midpoint_if_valid,
    torso_length,
)
from cactus_cv.schema import JOINT_INDEX, PoseFrame, ReadinessStatus


@dataclass
class CoachFeedback:
    """Instant coaching diagnosis for one live video frame."""

    framing_ok: bool
    orientation_ok: bool
    ready_to_start: bool
    primary_cue: str
    secondary_cues: list[str] = field(default_factory=list)
    turn_instruction: str | None = None
    body_yaw_proxy: float | None = None  # z_left_shoulder - z_right_shoulder


def _estimate_shoulder_yaw(pose: PoseFrame, min_vis: float = 0.35) -> tuple[float | None, float | None]:
    """Return ``(z_diff, shoulder_to_torso_ratio)``.

    MediaPipe ``z`` is negative when a joint is closer to the camera.
    In a **mirrored** webcam view:
      - If ``z_left - z_right > 0``: left shoulder is farther back (user's body
        is angled toward their left on screen) -> instruct "Turn slightly right"
        to square back up to the camera.
      - If ``z_left - z_right < 0``: right shoulder is farther back -> instruct
        "Turn slightly left" to face the camera.
    """
    ls_i, rs_i = JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]
    if pose.visibility[ls_i] < min_vis or pose.visibility[rs_i] < min_vis:
        return None, None

    ls = pose.coords[ls_i]
    rs = pose.coords[rs_i]
    sh_width = float(np.linalg.norm(ls - rs))
    torso = torso_length(pose, min_vis)
    sh_ratio = (sh_width / torso) if (not math.isnan(torso) and torso > 1.0) else None

    z_diff: float | None = None
    if pose.z_coords is not None:
        z_diff = float(pose.z_coords[ls_i] - pose.z_coords[rs_i])
    return z_diff, sh_ratio


def evaluate_live_positioning(
    pose: PoseFrame | None,
    readiness: ReadinessStatus,
    exercise: str,
    min_vis: float = 0.35,
) -> CoachFeedback:
    """Produce immediate framing & left/right turn instructions for the live view."""
    if pose is None or readiness.num_people_detected == 0:
        return CoachFeedback(
            framing_ok=False,
            orientation_ok=False,
            ready_to_start=False,
            primary_cue="Step into the camera frame so your full body is visible.",
        )

    cues: list[str] = []
    framing_ok = True

    # 1. Missing body parts (Gate 0 visibility)
    if readiness.missing_joints:
        framing_ok = False
        if any("ankle" in j for j in readiness.missing_joints):
            cues.append("Step back so both feet and ankles are visible.")
        elif any("shoulder" in j for j in readiness.missing_joints):
            cues.append("Move back or tilt camera up so your shoulders are visible.")
        else:
            cues.append("Clear anything blocking your hips or knees.")

    # 2. Frame centering, headroom & distance (when image_size is known)
    if pose.image_size is not None and framing_ok:
        img_w, img_h = pose.image_size
        vis_mask = pose.visibility >= min_vis
        if np.count_nonzero(vis_mask) >= 4:
            xs = pose.coords[vis_mask, 0]
            ys = pose.coords[vis_mask, 1]
            cx = float(np.mean(xs)) / max(img_w, 1)
            body_h_ratio = float(np.max(ys) - np.min(ys)) / max(img_h, 1)
            top_margin = float(np.min(ys)) / max(img_h, 1)

            if body_h_ratio < 0.35:
                framing_ok = False
                cues.append("Move a little closer to the camera.")
            elif body_h_ratio > 0.90:
                framing_ok = False
                cues.append("Step back slightly so your whole body fits.")

            if cx < 0.28:
                framing_ok = False
                cues.append("Step slightly to your right (center in frame).")
            elif cx > 0.72:
                framing_ok = False
                cues.append("Step slightly to your left (center in frame).")

            if exercise == "jump_in_place" and top_margin < 0.14:
                framing_ok = False
                cues.append("Leave more space above your head for jumping.")

    # 3. Orientation / turn coaching (3D shoulder depth + width ratio)
    orientation_ok = True
    turn_msg: str | None = None
    z_diff, sh_ratio = _estimate_shoulder_yaw(pose, min_vis)

    if exercise in ("single_leg_stance", "jump_in_place"):
        # Target: Front view (0° facing camera).
        if z_diff is not None:
            if z_diff > 0.14:
                orientation_ok = False
                turn_msg = "Turn slightly right to face the camera."
            elif z_diff < -0.14:
                orientation_ok = False
                turn_msg = "Turn slightly left to face the camera."
        elif sh_ratio is not None and sh_ratio < 0.32:
            orientation_ok = False
            turn_msg = "Turn slightly to face the camera straight on."
    elif exercise == "squat":
        # Target: ~45° oblique (semi-side) view so knee flexion is clearly visible.
        if sh_ratio is not None and sh_ratio < 0.14:
            orientation_ok = False
            turn_msg = "Turn slightly toward the camera (~45° angle)."
        elif z_diff is not None and abs(z_diff) < 0.08 and (sh_ratio is None or sh_ratio > 0.60):
            orientation_ok = False
            turn_msg = "Turn slightly left or right (~45°) so your knees show clearly."
        elif z_diff is None and sh_ratio is not None and sh_ratio > 0.68:
            orientation_ok = False
            turn_msg = "Turn slightly sideways (~45°) for a clearer squat view."

    if turn_msg:
        cues.insert(0, turn_msg)

    if readiness.other_person_present:
        cues.append("Helper detected — keeping focus on the child.")

    ready = framing_ok and orientation_ok
    if ready:
        primary = "Great position! Hold still to start…"
        secondary = cues
    else:
        primary = cues[0] if cues else "Adjust your position to get ready."
        secondary = cues[1:]

    return CoachFeedback(
        framing_ok=framing_ok,
        orientation_ok=orientation_ok,
        ready_to_start=ready,
        primary_cue=primary,
        secondary_cues=secondary,
        turn_instruction=turn_msg,
        body_yaw_proxy=round(z_diff, 3) if z_diff is not None else None,
    )


def evaluate_live_form_cue(
    pose: PoseFrame | None,
    exercise: str,
    elapsed_s: float,
    attempt_frames: list[PoseFrame],
    min_vis: float = 0.30,
) -> str:
    """Return an immediate encouraging/corrective cue DURING a timed attempt."""
    if pose is None:
        return "Step back into the camera view!"

    if exercise == "single_leg_stance":
        la = get_joint(pose, "left_ankle", min_vis)
        ra = get_joint(pose, "right_ankle", min_vis)
        ref_leg = estimate_leg_length(attempt_frames[-15:] or [pose], min_vis)
        if la is not None and ra is not None and not math.isnan(ref_leg):
            elev = abs(float(la[1]) - float(ra[1])) / max(ref_leg, 1.0)
            if elev < 0.10:
                return "Lift one foot clearly off the floor and balance!"
            return f"Awesome balance — hold steady! ({elapsed_s:.1f} s)"
        return "Keep both feet visible while balancing."

    if exercise == "squat":
        lk, rk = knee_angles(pose, min_vis)
        valid = [k for k in (lk, rk) if not math.isnan(k)]
        if not valid:
            return "Keep your legs visible at a ~45° angle."
        avg_k = float(np.mean(valid))
        if avg_k <= 112.0:
            return f"Great depth ({avg_k:.0f}°) — now stand tall!"
        if avg_k <= 135.0:
            return f"Good bend ({avg_k:.0f}°) — bend slightly deeper if comfortable!"
        return "Bend your knees down into a squat, then stand back up."

    if exercise == "jump_in_place":
        if elapsed_s < 1.0:
            return "Stand still briefly to lock floor baseline…"
        hm = midpoint_if_valid(pose, "left_hip", "right_hip", min_vis)
        if hm is not None and len(attempt_frames) >= 8:
            # Check if user already moved clearly upward compared to initial baseline.
            base_ys = [
                float(m[1]) for f in attempt_frames[:8]
                if (m := midpoint_if_valid(f, "left_hip", "right_hip", min_vis)) is not None
            ]
            torso = torso_length(pose, min_vis)
            if base_ys and not math.isnan(torso) and (np.median(base_ys) - float(hm[1])) / torso > 0.10:
                return "Nice jump! Land softly in the same spot!"
        return "Jump UP with both feet together!"

    return "Keep going!"


class CueDebouncer:
    """Prevents live instruction banners from flickering faster than a human can read."""

    def __init__(self, min_hold_s: float = 0.45) -> None:
        self.min_hold_s = min_hold_s
        self._current_cue: str = ""
        self._last_change_s: float = -1e9

    def reset(self) -> None:
        self._current_cue = ""
        self._last_change_s = -1e9

    def update(self, cue: str, now_s: float) -> str:
        if not self._current_cue or (now_s - self._last_change_s) >= self.min_hold_s:
            if cue != self._current_cue:
                self._current_cue = cue
                self._last_change_s = now_s
        return self._current_cue


class AutoStartStateMachine:
    """Hands-free timing state machine: ALIGNING -> READY_LOCK -> COUNTDOWN -> RECORDING -> COMPLETED."""

    def __init__(
        self,
        ready_hold_s: float = 1.5,
        countdown_s: float = 3.0,
        record_window_s: float = 6.0,
    ) -> None:
        self.ready_hold_s = ready_hold_s
        self.countdown_s = countdown_s
        self.record_window_s = record_window_s
        self.state: str = "ALIGNING"
        self._phase_start: float | None = None
        self.progress: float = 0.0
        self.countdown_value: int = int(math.ceil(countdown_s))
        self.elapsed_recording_s: float = 0.0
        self.remaining_recording_s: float = record_window_s

    def reset(self) -> None:
        self.state = "ALIGNING"
        self._phase_start = None
        self.progress = 0.0
        self.countdown_value = int(math.ceil(self.countdown_s))
        self.elapsed_recording_s = 0.0
        self.remaining_recording_s = self.record_window_s

    def update(self, ready_to_start: bool, now_s: float) -> str | None:
        """Advance state machine by one frame. Returns event name on transitions."""
        if self.state == "ALIGNING":
            if ready_to_start:
                self.state = "READY_LOCK"
                self._phase_start = now_s
                self.progress = 0.0
                return "entered_ready_lock"
            self.progress = 0.0
            return None

        if self.state == "READY_LOCK":
            if not ready_to_start:
                self.state = "ALIGNING"
                self._phase_start = None
                self.progress = 0.0
                return "lost_ready_lock"
            elapsed = now_s - (self._phase_start or now_s)
            self.progress = min(1.0, elapsed / max(self.ready_hold_s, 1e-3))
            if elapsed >= self.ready_hold_s:
                self.state = "COUNTDOWN"
                self._phase_start = now_s
                self.countdown_value = int(math.ceil(self.countdown_s))
                return "countdown_started"
            return None

        if self.state == "COUNTDOWN":
            elapsed = now_s - (self._phase_start or now_s)
            rem = self.countdown_s - elapsed
            if rem <= 0.0:
                self.state = "RECORDING"
                self._phase_start = now_s
                self.countdown_value = 0
                self.elapsed_recording_s = 0.0
                self.remaining_recording_s = self.record_window_s
                return "recording_started"
            new_val = int(math.ceil(rem))
            ticked = new_val != self.countdown_value
            self.countdown_value = new_val
            return "countdown_tick" if ticked else None

        if self.state == "RECORDING":
            elapsed = now_s - (self._phase_start or now_s)
            self.elapsed_recording_s = elapsed
            self.remaining_recording_s = max(0.0, self.record_window_s - elapsed)
            self.progress = min(1.0, elapsed / max(self.record_window_s, 1e-3))
            if elapsed >= self.record_window_s:
                self.state = "COMPLETED"
                self._phase_start = now_s
                return "recording_completed"
            return None

        return None
