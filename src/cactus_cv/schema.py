"""Canonical skeleton schema and data contracts shared across the pipeline.

WHY THIS MODULE EXISTS:
  Public datasets (MMASD, K-DST) release OpenPose BODY_25 keypoints (25 joints),
  while our live camera pipeline runs MediaPipe Pose Landmarker (33 landmarks).
  You cannot train a model on OpenPose indices and evaluate it on MediaPipe
  indices. Mapping BOTH into a single 13-joint canonical layout makes all
  downstream geometry, features, and models completely backend-agnostic.

COORDINATE CONVENTION:
  In BOTH OpenPose and MediaPipe image coordinates:
    - x increases LEFT -> RIGHT
    - y increases TOP  -> BOTTOM  (so "higher in the air" means SMALLER y!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# 13 core anatomical joints present in BOTH OpenPose BODY_25 and MediaPipe Pose 33.
CANONICAL_JOINTS: tuple[str, ...] = (
    "nose",            # 0
    "left_shoulder",   # 1
    "right_shoulder",  # 2
    "left_elbow",      # 3
    "right_elbow",     # 4
    "left_wrist",      # 5
    "right_wrist",     # 6
    "left_hip",        # 7
    "right_hip",       # 8
    "left_knee",       # 9
    "right_knee",      # 10
    "left_ankle",      # 11
    "right_ankle",     # 12
)

JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_JOINTS)}
NUM_JOINTS: int = len(CANONICAL_JOINTS)

# Skeleton edges for visualization (pairs of canonical joint indices).
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (1, 2),   # shoulders
    (1, 3), (3, 5),   # left arm
    (2, 4), (4, 6),   # right arm
    (1, 7), (2, 8),   # torso sides
    (7, 8),   # hips
    (7, 9), (9, 11),  # left leg
    (8, 10), (10, 12),  # right leg
    (0, 1), (0, 2),   # head to shoulders
)

# Source index -> Canonical index mappings.
OPENPOSE_BODY25_TO_CANONICAL: dict[int, int] = {
    0: 0,   # Nose
    5: 1,   # LShoulder
    2: 2,   # RShoulder
    6: 3,   # LElbow
    3: 4,   # RElbow
    7: 5,   # LWrist
    4: 6,   # RWrist
    12: 7,  # LHip
    9: 8,   # RHip
    13: 9,  # LKnee
    10: 10, # RKnee
    14: 11, # LAnkle
    11: 12, # RAnkle
}

MEDIAPIPE_33_TO_CANONICAL: dict[int, int] = {
    0: 0,   # NOSE
    11: 1,  # LEFT_SHOULDER
    12: 2,  # RIGHT_SHOULDER
    13: 3,  # LEFT_ELBOW
    14: 4,  # RIGHT_ELBOW
    15: 5,  # LEFT_WRIST
    16: 6,  # RIGHT_WRIST
    23: 7,  # LEFT_HIP
    24: 8,  # RIGHT_HIP
    25: 9,  # LEFT_KNEE
    26: 10, # RIGHT_KNEE
    27: 11, # LEFT_ANKLE
    28: 12, # RIGHT_ANKLE
}

SUPPORTED_EXERCISES: tuple[str, ...] = (
    "single_leg_stance",
    "squat",
    "jump_in_place",
)


@dataclass
class PoseFrame:
    """Single-frame 2D pose stored in the canonical 13-joint layout."""

    coords: np.ndarray        # float32, shape (13, 2) -> (x, y)
    visibility: np.ndarray    # float32, shape (13,)   -> confidence in [0, 1]
    timestamp_s: float        # seconds from start of stream/clip
    image_size: tuple[int, int] | None = None  # (width, height) when known
    source: str = "unknown"   # "mediapipe" | "openpose_kdst" | "openpose_mmasd"
    # Optional relative depth from MediaPipe (negative = closer to camera).
    # Used for live left/right turn coaching; None for 2D OpenPose datasets.
    z_coords: np.ndarray | None = None  # float32, shape (13,)

    def point(self, joint_name: str) -> np.ndarray:
        return self.coords[JOINT_INDEX[joint_name]]

    def vis(self, joint_name: str) -> float:
        return float(self.visibility[JOINT_INDEX[joint_name]])

    def copy(self) -> "PoseFrame":
        return PoseFrame(
            coords=self.coords.copy(),
            visibility=self.visibility.copy(),
            timestamp_s=self.timestamp_s,
            image_size=self.image_size,
            source=self.source,
            z_coords=self.z_coords.copy() if self.z_coords is not None else None,
        )


@dataclass
class ReadinessStatus:
    """Output of Gate 0 (readiness & framing check) on a single frame."""

    ready: bool
    other_person_present: bool
    num_people_detected: int
    missing_joints: list[str] = field(default_factory=list)
    cues: list[str] = field(default_factory=list)


@dataclass
class AssessmentResult:
    """Structured output contract defined in docs/phase1_problem_spec.md (V1.0)."""

    status: str  # "not_ready" | "wrong_exercise" | "in_progress" | "assessed"
    exercise: str
    verified: bool
    is_correct: bool | None
    score: float | None
    measurements: dict[str, float] = field(default_factory=dict)
    feedback: list[str] = field(default_factory=list)
    assessment_mode: str = "biomechanical_rules"  # or "hybrid_ml_and_rules" | "hybrid_sequence_ml_and_rules"
    ml_probability_correct: float | None = None
    disclaimer: str = (
        "Objective movement-feature summary for educational/screening support only. "
        "Not a medical diagnosis."
    )
    hard_constraints_passed: bool | None = None
    failed_constraints: list[str] = field(default_factory=list)
    data_quality_score: float | None = None
    reliability: str | None = None  # "high" | "medium" | "low"
    scoring_basis: str = "engineering_thresholds_unvalidated"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def empty_pose_frame(timestamp_s: float = 0.0, source: str = "empty") -> PoseFrame:
    """Return an all-zero-visibility PoseFrame (useful when nobody is detected)."""
    return PoseFrame(
        coords=np.zeros((NUM_JOINTS, 2), dtype=np.float32),
        visibility=np.zeros((NUM_JOINTS,), dtype=np.float32),
        timestamp_s=timestamp_s,
        source=source,
    )


def from_openpose_kdst(
    pose_flat: list[float],
    scores: list[float],
    timestamp_s: float,
    image_size: tuple[int, int] | None = (1920, 1080),
) -> PoseFrame:
    """Convert one K-DST OpenPose BODY_25 skeleton (stride-2 pose + score list)."""
    coords = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
    vis = np.zeros((NUM_JOINTS,), dtype=np.float32)
    for src_idx, dst_idx in OPENPOSE_BODY25_TO_CANONICAL.items():
        if src_idx * 2 + 1 < len(pose_flat) and src_idx < len(scores):
            x = float(pose_flat[src_idx * 2])
            y = float(pose_flat[src_idx * 2 + 1])
            c = float(scores[src_idx])
            # WHY: OpenPose encodes missing joints as (0, 0, 0). Mark vis=0 explicitly.
            if c > 0.0 and (x != 0.0 or y != 0.0):
                coords[dst_idx] = (x, y)
                vis[dst_idx] = float(np.clip(c, 0.0, 1.0))
    return PoseFrame(
        coords=coords,
        visibility=vis,
        timestamp_s=timestamp_s,
        image_size=image_size,
        source="openpose_kdst",
    )


def from_openpose_mmasd(
    keypoints_flat: list[float],
    timestamp_s: float,
    image_size: tuple[int, int] | None = None,
) -> PoseFrame:
    """Convert one MMASD OpenPose BODY_25 skeleton (stride-3 flat x,y,c list)."""
    coords = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
    vis = np.zeros((NUM_JOINTS,), dtype=np.float32)
    for src_idx, dst_idx in OPENPOSE_BODY25_TO_CANONICAL.items():
        base = src_idx * 3
        if base + 2 < len(keypoints_flat):
            x = float(keypoints_flat[base])
            y = float(keypoints_flat[base + 1])
            c = float(keypoints_flat[base + 2])
            if c > 0.0 and (x != 0.0 or y != 0.0):
                coords[dst_idx] = (x, y)
                vis[dst_idx] = float(np.clip(c, 0.0, 1.0))
    return PoseFrame(
        coords=coords,
        visibility=vis,
        timestamp_s=timestamp_s,
        image_size=image_size,
        source="openpose_mmasd",
    )


def from_mediapipe_landmarks(
    landmarks: Any,
    image_width: int,
    image_height: int,
    timestamp_s: float,
) -> PoseFrame:
    """Convert MediaPipe PoseLandmarker normalized landmarks to pixel PoseFrame.

    WHY pixel coordinates (x * width, y * height)?
      MediaPipe normalizes x by image WIDTH and y by image HEIGHT separately.
      On a 16:9 frame (e.g. 1280x720), using raw normalized [0, 1] values
      stretches vertical angles! Multiplying by (width, height) restores true
      geometric angles before torso/leg length normalization.
    """
    coords = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
    z_coords = np.zeros((NUM_JOINTS,), dtype=np.float32)
    vis = np.zeros((NUM_JOINTS,), dtype=np.float32)
    for src_idx, dst_idx in MEDIAPIPE_33_TO_CANONICAL.items():
        if src_idx < len(landmarks):
            lm = landmarks[src_idx]
            coords[dst_idx] = (float(lm.x) * image_width, float(lm.y) * image_height)
            z_coords[dst_idx] = float(getattr(lm, "z", 0.0))
            v = getattr(lm, "visibility", None)
            if v is None:
                v = getattr(lm, "presence", 1.0)
            vis[dst_idx] = float(np.clip(v, 0.0, 1.0))
    return PoseFrame(
        coords=coords,
        visibility=vis,
        timestamp_s=timestamp_s,
        image_size=(image_width, image_height),
        source="mediapipe",
        z_coords=z_coords,
    )
