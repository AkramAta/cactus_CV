"""Gate 0: Readiness checking, child isolation & multi-person tracking.

WHY THIS MODULE EXISTS:
  In our Phase 2 EDA of MMASD, 95% of Tree Pose frames and 99% of Squat frames
  contained 3+ detected people! Simply taking ``people[0]`` silently swaps
  between the child, the therapist, and parents.

  This module solves that with a lightweight, zero-extra-dependency tracker:
    1. Matches candidate skeletons across frames by hip-center proximity.
    2. Prefers tracks that are continuous, well-visible, centered, and —
       when multiple full skeletons are present — slightly smaller in height
       (heuristic for child vs. standing adult helper).
    3. Reports framing readiness cues (e.g., "Step back so both ankles show").

  An optional lazy ``YoloPersonDetector`` wrapper is also included for future
  multi-person ROI cropping if ``ultralytics`` is installed.
"""

from __future__ import annotations

import numpy as np

from cactus_cv.schema import JOINT_INDEX, PoseFrame, ReadinessStatus

CRITICAL_JOINTS: tuple[str, ...] = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _hip_center(frame: PoseFrame, min_vis: float = 0.25) -> np.ndarray | None:
    lh_idx, rh_idx = JOINT_INDEX["left_hip"], JOINT_INDEX["right_hip"]
    pts = []
    if frame.visibility[lh_idx] >= min_vis:
        pts.append(frame.coords[lh_idx])
    if frame.visibility[rh_idx] >= min_vis:
        pts.append(frame.coords[rh_idx])
    if not pts:
        # Fallback to any visible joint so partial skeletons remain trackable.
        vis_mask = frame.visibility >= min_vis
        if not np.any(vis_mask):
            return None
        return np.mean(frame.coords[vis_mask], axis=0)
    return np.mean(pts, axis=0)


def _skeleton_height(frame: PoseFrame, min_vis: float = 0.25) -> float:
    vis_mask = frame.visibility >= min_vis
    if np.count_nonzero(vis_mask) < 2:
        return 0.0
    ys = frame.coords[vis_mask, 1]
    return float(np.max(ys) - np.min(ys))


def _mean_visibility(frame: PoseFrame) -> float:
    idxs = [JOINT_INDEX[j] for j in CRITICAL_JOINTS]
    return float(np.mean(frame.visibility[idxs]))


def check_readiness(
    frame: PoseFrame | None,
    num_people_detected: int,
    min_visibility: float = 0.35,
) -> ReadinessStatus:
    """Evaluate Gate 0 framing & visibility readiness for a single frame."""
    other_present = num_people_detected > 1
    if frame is None or num_people_detected == 0:
        return ReadinessStatus(
            ready=False,
            other_person_present=False,
            num_people_detected=0,
            missing_joints=list(CRITICAL_JOINTS),
            cues=["Please step into the camera frame so your full body is visible."],
        )

    missing = [j for j in CRITICAL_JOINTS if frame.vis(j) < min_visibility]
    cues: list[str] = []
    if missing:
        if any("ankle" in j for j in missing):
            cues.append("Step back slightly so both feet and ankles are visible.")
        if any("shoulder" in j for j in missing):
            cues.append("Make sure your head and shoulders are inside the frame.")
        if any("hip" in j or "knee" in j for j in missing):
            cues.append("Clear any objects blocking your hips or knees.")
    if other_present:
        cues.append("Helper detected — keeping focus on the child.")

    return ReadinessStatus(
        ready=len(missing) == 0,
        other_person_present=other_present,
        num_people_detected=num_people_detected,
        missing_joints=missing,
        cues=cues,
    )


class ChildSkeletonTracker:
    """Online (causal) target-person selector for live multi-person frames."""

    def __init__(self, max_jump_px: float = 250.0, prefer_smaller_person: bool = True) -> None:
        self.max_jump_px = max_jump_px
        self.prefer_smaller_person = prefer_smaller_person
        self._last_center: np.ndarray | None = None
        self._last_height: float | None = None
        self._miss_count: int = 0

    def reset(self) -> None:
        self._last_center = None
        self._last_height = None
        self._miss_count = 0

    def select(self, candidates: list[PoseFrame]) -> tuple[PoseFrame | None, bool]:
        """Return ``(selected_child_pose, other_person_present)``."""
        if not candidates:
            self._miss_count += 1
            if self._miss_count > 15:
                self.reset()
            return None, False

        other_present = len(candidates) > 1
        scored: list[tuple[float, PoseFrame, np.ndarray, float]] = []

        heights = [_skeleton_height(c) for c in candidates]
        max_h = max(heights) if heights else 1.0

        for cand, h in zip(candidates, heights):
            center = _hip_center(cand)
            if center is None:
                continue
            vis_score = _mean_visibility(cand)

            if self._last_center is not None:
                dist = float(np.linalg.norm(center - self._last_center))
                # Normalize distance relative to body height (or fallback constant).
                scale = max(self._last_height or self.max_jump_px, 50.0)
                continuity_score = max(0.0, 1.0 - dist / (1.8 * scale))
                score = 0.65 * continuity_score + 0.35 * vis_score
            else:
                # Initial lock: prioritize visibility and (optionally) smaller stature
                # when a clearly taller adult is also visible with full body.
                size_ratio = (h / max_h) if max_h > 1e-3 else 1.0
                if self.prefer_smaller_person and len(candidates) > 1 and vis_score > 0.45:
                    # Sweet spot: ~0.45-0.80 of tallest person (avoid tiny background noise).
                    child_size_bonus = 1.0 if 0.35 <= size_ratio <= 0.85 else 0.7
                else:
                    child_size_bonus = 1.0
                score = vis_score * child_size_bonus

            scored.append((score, cand, center, h))

        if not scored:
            self._miss_count += 1
            return None, other_present

        scored.sort(key=lambda item: item[0], reverse=True)
        _, best_pose, best_center, best_height = scored[0]
        self._last_center = best_center
        self._last_height = best_height if best_height > 0 else self._last_height
        self._miss_count = 0
        return best_pose, other_present


def select_child_sequence_from_multipeople(
    frames_candidates: list[list[PoseFrame]],
) -> list[PoseFrame]:
    """Select one coherent target skeleton sequence across multi-person frames.

    Used when loading MMASD (95-99% multi-person frames) and K-DST (9.3%).
    """
    tracker = ChildSkeletonTracker(prefer_smaller_person=True)
    selected: list[PoseFrame] = []
    for candidates in frames_candidates:
        pose, _ = tracker.select(candidates)
        if pose is not None:
            selected.append(pose)
    return selected


class YoloPersonDetector:
    """Optional YOLOv8/YOLO11 person-box detector (requires ``ultralytics``).

    We keep this import lazy so the core project runs with zero extra bloat
    when MediaPipe multi-pose + ChildSkeletonTracker is sufficient.
    """

    def __init__(self, model_name: str = "yolo11n.pt", conf: float = 0.4) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Optional YOLO detector requires 'ultralytics'. "
                "Install it with: pip install ultralytics"
            ) from exc
        self._model = YOLO(model_name)
        self.conf = conf

    def detect_people(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Return list of ``(x1, y1, x2, y2, confidence)`` boxes for COCO class 0 (person)."""
        results = self._model.predict(frame_bgr, classes=[0], conf=self.conf, verbose=False)
        boxes: list[tuple[int, int, int, int, float]] = []
        for res in results:
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                c = float(box.conf[0].item())
                boxes.append((int(x1), int(y1), int(x2), int(y2), c))
        return boxes
