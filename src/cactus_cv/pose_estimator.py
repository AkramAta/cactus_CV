"""MediaPipe Pose Landmarker wrapper and skeleton drawing utilities.

Uses the modern MediaPipe Tasks API (``PoseLandmarker``) with ``num_poses=3``
so Gate 0 can detect whether a parent/therapist is also standing in the frame.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cactus_cv.schema import (
    NUM_JOINTS,
    SKELETON_EDGES,
    PoseFrame,
    from_mediapipe_landmarks,
)

DEFAULT_MODEL_PATH = Path("models/pose_landmarker_full.task")
FALLBACK_MODEL_PATH = Path("models/pose_landmarker_lite.task")


def resolve_pose_model_path(
    preferred: str | Path = DEFAULT_MODEL_PATH,
    fallback: str | Path = FALLBACK_MODEL_PATH,
) -> Path:
    """Return preferred pose model if present, otherwise fall back to Lite/configured fallback."""
    cand = Path(preferred)
    if cand.exists():
        return cand
    fb = Path(fallback)
    if fb.exists():
        return fb
    return cand


class MediaPipePoseEstimator:
    """Wraps ``mediapipe.tasks.python.vision.PoseLandmarker`` for live/offline use."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        fallback_model_path: str | Path = FALLBACK_MODEL_PATH,
        num_poses: int = 3,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: str = "VIDEO",
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_file = resolve_pose_model_path(model_path, fallback_model_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"MediaPipe Pose model not found at {model_path} (or fallback {fallback_model_path}). "
                "Download pose_landmarker_full.task or pose_landmarker_lite.task into models/."
            )

        self._mp = mp
        self._running_mode = running_mode.upper()
        mode_enum = (
            vision.RunningMode.VIDEO
            if self._running_mode == "VIDEO"
            else vision.RunningMode.IMAGE
        )
        # On Windows, reading bytes into model_asset_buffer avoids any non-ASCII
        # path issues inside MediaPipe's native C++ loader.
        base_options = mp_python.BaseOptions(model_asset_buffer=model_file.read_bytes())
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mode_enum,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def reset_tracking_gap(self, jump_ms: int = 10_000) -> None:
        """Advance monotonic timestamp to break temporal ROI tracking across videos.

        Avoids destroying/recreating LiteRT handles on Windows (which can trigger
        native 0xc0000008 crashes when done repeatedly across threads).
        """
        if self._last_timestamp_ms >= 0:
            self._last_timestamp_ms += jump_ms

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "MediaPipePoseEstimator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> list[PoseFrame]:
        """Run pose estimation on one BGR OpenCV frame and return canonical PoseFrames."""
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)

        if self._running_mode == "VIDEO":
            # WHY: MediaPipe VIDEO mode requires strictly monotonically increasing ms.
            ts_ms = max(int(round(timestamp_s * 1000.0)), self._last_timestamp_ms + 1)
            self._last_timestamp_ms = ts_ms
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        else:
            result = self._landmarker.detect(mp_image)

        poses: list[PoseFrame] = []
        for lm_list in result.pose_landmarks:
            poses.append(from_mediapipe_landmarks(lm_list, w, h, timestamp_s))
        return poses


def draw_skeleton(
    frame_bgr: np.ndarray,
    pose: PoseFrame | None,
    min_vis: float = 0.30,
    joint_color: tuple[int, int, int] = (0, 230, 120),
    bone_color: tuple[int, int, int] = (255, 200, 60),
    radius: int = 5,
    thickness: int = 2,
) -> np.ndarray:
    """Draw canonical 13-joint skeleton overlay onto a copy of ``frame_bgr``."""
    canvas = frame_bgr.copy()
    if pose is None:
        return canvas

    for a, b in SKELETON_EDGES:
        if pose.visibility[a] >= min_vis and pose.visibility[b] >= min_vis:
            pt_a = (int(round(pose.coords[a, 0])), int(round(pose.coords[a, 1])))
            pt_b = (int(round(pose.coords[b, 0])), int(round(pose.coords[b, 1])))
            cv2.line(canvas, pt_a, pt_b, bone_color, thickness, cv2.LINE_AA)

    for j in range(NUM_JOINTS):
        if pose.visibility[j] >= min_vis:
            pt = (int(round(pose.coords[j, 0])), int(round(pose.coords[j, 1])))
            cv2.circle(canvas, pt, radius, joint_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, radius, (20, 20, 20), 1, cv2.LINE_AA)

    return canvas
