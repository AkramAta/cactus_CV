"""Dataset loaders for K-DST (ZIP), MMASD (ZIP), and own collected CSV metadata.

All loaders stream directly from ZIP archives so we never unpack 250k+ tiny
JSON files onto Windows NTFS.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

from cactus_cv.filters import smooth_sequence
from cactus_cv.person_tracker import select_child_sequence_from_multipeople
from cactus_cv.schema import (
    PoseFrame,
    from_openpose_kdst,
    from_openpose_mmasd,
)


@dataclass
class ClipRecord:
    """In-memory normalized clip ready for feature extraction and child-wise CV."""

    clip_id: str
    child_id: str
    camera_id: str
    label_str: str
    binary_correct: int  # 1 == Good/Perfect, 0 == Bad (only defined for K-DST / own data)
    frames: list[PoseFrame]
    activity_class: str = ""


def load_kdst_task(
    zip_path: str | Path,
    task_id: str,
    min_frames: int = 15,
    fps: float = 30.0,
    apply_smoothing: bool = True,
) -> list[ClipRecord]:
    """Load one K-DST Group B gross-motor task directly from ``B_skel.zip``.

    Verified K-DST Group B tasks (from official 22ActionRecognitionTool):
      - task_id="1" : Standing on one leg for 3 sec  (Single Leg Stance)
      - task_id="2" : Hopping with one leg
      - task_id="3" : Long jump / big jump feet together (closest Jump match)
      - task_id="4" : Catching the ball
    """
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"K-DST archive not found: {zpath}")

    records: list[ClipRecord] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        members = sorted(
            n for n in zf.namelist()
            if n.endswith(".json") and f"_GMS_{task_id}_" in n
        )
        for member in members:
            stem = Path(member).stem  # B010_GMS_1_1_1
            parts = stem.split("_")
            if len(parts) != 5:
                continue
            child_id, _, _, _trial, cam_id = parts

            payload = json.loads(zf.read(member))
            raw_frames = payload.get("data", [])
            if len(raw_frames) < min_frames:
                continue

            label_str = str(payload.get("label", ""))
            if label_str not in ("Bad", "Good", "Perfect"):
                continue

            candidates_per_frame: list[list[PoseFrame]] = []
            for idx, frame_obj in enumerate(raw_frames):
                ts = float(frame_obj.get("frame_index", idx + 1) - 1) / fps
                skels = frame_obj.get("skeleton", [])
                frame_cands: list[PoseFrame] = []
                for skel in skels:
                    pose = skel.get("pose", [])
                    score = skel.get("score", [])
                    if len(pose) >= 50 and len(score) >= 25:
                        frame_cands.append(from_openpose_kdst(pose, score, timestamp_s=ts))
                candidates_per_frame.append(frame_cands)

            seq = select_child_sequence_from_multipeople(candidates_per_frame)
            if len(seq) < min_frames:
                continue
            if apply_smoothing:
                seq = smooth_sequence(seq)

            records.append(
                ClipRecord(
                    clip_id=stem,
                    child_id=child_id,
                    camera_id=cam_id,
                    label_str=label_str,
                    binary_correct=1 if label_str in ("Good", "Perfect") else 0,
                    frames=seq,
                    activity_class=f"kdst_B_task_{task_id}",
                )
            )
    return records


def load_mmasd_clips(
    zip_path: str | Path,
    target_classes: tuple[str, ...] = ("tree_pose_tr", "squat_sq"),
    max_other_clips_per_class: int = 30,
    max_frames_per_clip: int = 90,
    fps: float = 30.0,
    apply_smoothing: bool = True,
) -> list[ClipRecord]:
    """Load MMASD clips from ``2D_openpose.zip`` for Gate 1 Exercise Verification.

    NOTE: MMASD provides ACTIVITY labels ONLY — never correctness labels.
    Each returned record maps ``label_str`` to:
      - ``"tree_pose_tr"`` (target)
      - ``"squat_sq"``     (target)
      - ``"other"``        (all other non-empty activity classes)
    Empty folders such as ``frog_pose_fg`` (0 JSON files) are skipped cleanly.
    """
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"MMASD archive not found: {zpath}")

    clip_to_frames: dict[tuple[str, str], list[str]] = defaultdict(list)
    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.namelist():
            if not member.endswith("_keypoints.json"):
                continue
            parts = member.split("/")
            if len(parts) < 4:
                continue
            activity_cls, clip_id = parts[1], parts[2]
            clip_to_frames[(activity_cls, clip_id)].append(member)

        # Group clips per class deterministically and cap non-target classes
        # for balanced Gate 1 verification training.
        by_class: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        for (cls, cid), frames in sorted(clip_to_frames.items()):
            by_class[cls].append((cid, sorted(frames)))

        selected: list[tuple[str, str, list[str]]] = []
        for cls, items in sorted(by_class.items()):
            if cls in target_classes:
                chosen = items
            else:
                if len(items) <= max_other_clips_per_class:
                    chosen = items
                else:
                    step = len(items) / max_other_clips_per_class
                    chosen = [items[int(i * step)] for i in range(max_other_clips_per_class)]
            for cid, frame_list in chosen:
                selected.append((cls, cid, frame_list))

        records: list[ClipRecord] = []
        for cls, clip_id, frame_list in selected:
            # Subsample frames evenly if clip is longer than max_frames_per_clip
            if len(frame_list) > max_frames_per_clip:
                step = len(frame_list) / max_frames_per_clip
                picked_indices = [int(i * step) for i in range(max_frames_per_clip)]
            else:
                picked_indices = list(range(len(frame_list)))

            candidates_per_frame: list[list[PoseFrame]] = []
            for f_idx in picked_indices:
                member = frame_list[f_idx]
                payload = json.loads(zf.read(member))
                people = payload.get("people", [])
                ts = float(f_idx) / fps
                frame_cands: list[PoseFrame] = []
                for p in people:
                    kp = p.get("pose_keypoints_2d", [])
                    if len(kp) >= 75:
                        frame_cands.append(from_openpose_mmasd(kp, timestamp_s=ts))
                candidates_per_frame.append(frame_cands)

            seq = select_child_sequence_from_multipeople(candidates_per_frame)
            if len(seq) < 10:
                continue
            if apply_smoothing:
                seq = smooth_sequence(seq)

            clip_parts = clip_id.split("_")
            child_id = clip_parts[1] if len(clip_parts) >= 2 else clip_id
            mapped_label = cls if cls in target_classes else "other"

            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    child_id=child_id,
                    camera_id="mmasd_home",
                    label_str=mapped_label,
                    binary_correct=-1,  # UNKNOWN — MMASD has no correctness labels!
                    frames=seq,
                    activity_class=cls,
                )
            )
    return records


def load_own_dataset_metadata(csv_path: str | Path) -> list[dict[str, str]]:
    """Load metadata rows following the Phase 1 self-collected dataset schema.

    Expected CSV columns:
      clip_id, child_id, age_months, exercise_type, camera_angle, fps,
      resolution, other_person_present, lighting_background, specialist_label,
      failure_reason_tags, specialist_notes, annotator_id
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
