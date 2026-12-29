"""Phase 2: Exploratory Data Analysis (EDA) for K-DST and MMASD skeleton datasets.

Reads directly from ZIP archives using Python's standard library so we never
extract hundreds of thousands of tiny JSON files onto Windows NTFS.

Usage:
    python scripts/explore_datasets.py
"""

from __future__ import annotations

import json
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration constants (keep magic numbers and paths in one place)
# ---------------------------------------------------------------------------
KDST_ZIP = Path("data/raw/kdst/B_skel.zip")
MMASD_ZIP = Path("data/raw/mmasd/2D_openpose.zip")

# OpenPose BODY_25 indices for the lower body joints most critical to
# Single Leg Stance, Squat, and Jump in Place.
LOWER_BODY_JOINTS: dict[int, str] = {
    8: "MidHip",
    9: "RHip",
    10: "RKnee",
    11: "RAnkle",
    12: "LHip",
    13: "LKnee",
    14: "LAnkle",
}

TARGET_MMASD_CLASSES = ("tree_pose_tr", "squat_sq")

KDST_CAMERA_NAMES: dict[str, str] = {
    "1": "front (0°)",
    "2": "right (45°)",
    "3": "left (45°)",
}


def deterministic_sample(items: list[str], max_samples: int) -> list[str]:
    """Return up to ``max_samples`` evenly spaced items without randomness.

    WHY: Deterministic sampling makes EDA reproducible — running this script
    twice produces identical statistics, unlike unseeded random sampling.
    """
    if len(items) <= max_samples:
        return items
    step = len(items) / max_samples
    return [items[int(i * step)] for i in range(max_samples)]


def print_summary_stats(label: str, values: list[int]) -> None:
    """Print min / median / max for a list of integers."""
    if not values:
        print(f"  {label}: (no data)")
        return
    med = statistics.median(values)
    print(f"  {label}: min={min(values)}, median={med:.1f}, max={max(values)}")


def explore_kdst(zip_path: Path, quality_sample_clips: int = 300) -> None:
    """Inspect K-DST Group B skeleton JSON clips inside ``zip_path``.

    K-DST schema:
      - One JSON file == ONE FULL CLIP (e.g., ``B/B010_GMS_1_1_1.json``).
      - Top-level keys: ``data`` (list of frames), ``label`` (Bad/Good/Perfect),
        ``label_index``.
      - Each frame has ``skeleton``: list of people, where each person stores
        ``pose`` (50 floats: x0, y0, ..., x24, y24) and ``score`` (25 floats).
    """
    print("=" * 72)
    print(f"PART A: K-DST GROUP B ({zip_path})")
    print("=" * 72)

    if not zip_path.exists():
        print(f"  [ERROR] File not found: {zip_path}")
        return

    with zipfile.ZipFile(zip_path, "r") as zf:
        clip_files = sorted(n for n in zf.namelist() if n.endswith(".json"))
        print(f"Total JSON clip files: {len(clip_files)}")

        # WHY: Always verify filename parsing rules and log anomalies instead of
        # silently skipping files that might contain data bugs.
        child_clip_counts: Counter[str] = Counter()
        task_counts: Counter[str] = Counter()
        camera_counts: Counter[str] = Counter()
        bad_filenames: list[str] = []

        for member in clip_files:
            stem = Path(member).stem  # e.g., B010_GMS_1_1_1
            parts = stem.split("_")
            if len(parts) != 5 or parts[1] != "GMS":
                bad_filenames.append(member)
                continue
            child_id, _, task_id, _trial, cam_id = parts
            child_clip_counts[child_id] += 1
            task_counts[task_id] += 1
            camera_counts[cam_id] += 1

        print(f"Unique children: {len(child_clip_counts)}")
        print_summary_stats("Clips per child", list(child_clip_counts.values()))
        if bad_filenames:
            print(f"Unexpected filename formats: {len(bad_filenames)} (e.g., {bad_filenames[:3]})")

        print("\nClip counts per camera view:")
        for cam_id in sorted(camera_counts):
            desc = KDST_CAMERA_NAMES.get(cam_id, "unknown")
            print(f"  Camera {cam_id} [{desc}]: {camera_counts[cam_id]}")

        # Sample clip indices deterministically so we only read each JSON once.
        sample_set = set(deterministic_sample(clip_files, quality_sample_clips))

        task_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
        frame_counts: list[int] = []
        empty_clips = 0
        corrupt_clips: list[str] = []

        skel_per_frame: Counter[str] = Counter()
        joint_total: Counter[int] = Counter()
        joint_missing: Counter[int] = Counter()
        x_min, x_max = float("inf"), float("-inf")
        y_min, y_max = float("inf"), float("-inf")

        for member in clip_files:
            try:
                payload = json.loads(zf.read(member))
            except (json.JSONDecodeError, UnicodeDecodeError):
                corrupt_clips.append(member)
                continue

            parts = Path(member).stem.split("_")
            task_id = parts[2] if len(parts) == 5 else "unknown"
            label = str(payload.get("label", "MISSING"))
            task_label_counts[task_id][label] += 1

            frames = payload.get("data", [])
            frame_counts.append(len(frames))
            if not frames:
                empty_clips += 1
                continue

            if member not in sample_set:
                continue

            # Audit skeleton quality on the deterministic clip subset.
            for frame in frames:
                skeletons = frame.get("skeleton", [])
                n_skel = len(skeletons)
                if n_skel == 0:
                    skel_per_frame["0"] += 1
                    continue
                if n_skel == 1:
                    skel_per_frame["1"] += 1
                else:
                    skel_per_frame["2+"] += 1

                person = skeletons[0]
                pose = person.get("pose", [])
                scores = person.get("score", [])
                if len(pose) < 50 or len(scores) < 25:
                    continue

                for idx in LOWER_BODY_JOINTS:
                    # K-DST stores x, y separately in `pose` (stride 2) and confidence in `score`.
                    x, y = pose[idx * 2], pose[idx * 2 + 1]
                    conf = scores[idx]
                    joint_total[idx] += 1
                    # WHY: OpenPose writes (0, 0, 0) for undetected/occluded joints.
                    if conf == 0.0:
                        joint_missing[idx] += 1
                    elif x != 0.0 or y != 0.0:
                        x_min = min(x_min, x)
                        x_max = max(x_max, x)
                        y_min = min(y_min, y)
                        y_max = max(y_max, y)

        print("\nFrame count per clip (across ALL clips):")
        print_summary_stats("Frames/clip", frame_counts)
        print(f"  Empty clips (0 frames): {empty_clips}")
        print(f"  Corrupt/unreadable JSONs: {len(corrupt_clips)}")

        print("\nTask x Expert Label distribution (check for class imbalance!):")
        labels_seen = sorted({lbl for c in task_label_counts.values() for lbl in c})
        header = f"  {'Task':<6}" + "".join(f"{lbl:>10}" for lbl in labels_seen) + f"{'Total':>10}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for task_id in sorted(task_label_counts):
            counts = task_label_counts[task_id]
            total = sum(counts.values())
            row = f"  {task_id:<6}" + "".join(f"{counts[lbl]:>10}" for lbl in labels_seen) + f"{total:>10}"
            print(row)

        print(f"\nSkeleton quality audit (deterministic sample of {len(sample_set)} clips):")
        total_sampled_frames = sum(skel_per_frame.values())
        for bucket in ("0", "1", "2+"):
            cnt = skel_per_frame[bucket]
            pct = (100.0 * cnt / total_sampled_frames) if total_sampled_frames else 0.0
            print(f"  Frames with {bucket} skeleton(s): {cnt} ({pct:.1f}%)")

        print("\nLower-body missing-keypoint rate (score == 0.0):")
        for idx, name in LOWER_BODY_JOINTS.items():
            tot = joint_total[idx]
            miss = joint_missing[idx]
            pct = (100.0 * miss / tot) if tot else 0.0
            print(f"  [{idx:>2}] {name:<7}: {miss:>6} / {tot:<6} ({pct:.1f}% missing)")

        if x_min < float("inf"):
            print(
                f"\nVisible lower-body coordinate range: "
                f"x=[{x_min:.1f}, {x_max:.1f}], y=[{y_min:.1f}, {y_max:.1f}] "
                f"-> pixel coordinates"
            )


def explore_mmasd(zip_path: Path, frames_per_class: int = 200) -> None:
    """Inspect MMASD 2D OpenPose skeleton frames inside ``zip_path``.

    MMASD schema:
      - One JSON file == ONE SINGLE FRAME:
        ``output/<activity_class>/<clip_id>/<clip_id>_<frame>_keypoints.json``
      - Top-level key ``people`` holds 0..N detected skeletons.
      - Each person's ``pose_keypoints_2d`` is 75 flat floats:
        ``[x0, y0, c0, x1, y1, c1, ..., x24, y24, c24]`` (stride 3).
    """
    print("\n" + "=" * 72)
    print(f"PART B: MMASD 2D OPENPOSE ({zip_path})")
    print("=" * 72)

    if not zip_path.exists():
        print(f"  [ERROR] File not found: {zip_path}")
        return

    with zipfile.ZipFile(zip_path, "r") as zf:
        frame_files = sorted(n for n in zf.namelist() if n.endswith("_keypoints.json"))
        print(f"Total frame JSON files: {len(frame_files)}")

        # Group frame files by (activity_class, clip_id).
        class_clips: dict[str, set[str]] = defaultdict(set)
        class_frames: dict[str, list[str]] = defaultdict(list)
        clip_frame_counts: Counter[str] = Counter()
        all_children: set[str] = set()
        class_children: dict[str, set[str]] = defaultdict(set)
        bad_paths: list[str] = []

        for member in frame_files:
            parts = member.split("/")
            if len(parts) < 4:
                bad_paths.append(member)
                continue
            activity_class, clip_id = parts[1], parts[2]
            class_clips[activity_class].add(clip_id)
            class_frames[activity_class].append(member)
            clip_frame_counts[clip_id] += 1

            # WHY: Clip names follow "<activity_code>_<child_id>_<day>_<clip>_<flag>".
            # Always print real examples below to verify this parsing assumption!
            clip_parts = clip_id.split("_")
            if len(clip_parts) >= 2:
                child_id = clip_parts[1]
                all_children.add(child_id)
                class_children[activity_class].add(child_id)

        total_clips = sum(len(s) for s in class_clips.values())
        print(f"Total unique clips: {total_clips}")
        print(f"Total unique children (parsed from clip_id): {len(all_children)}")
        print_summary_stats("Frames/clip", list(clip_frame_counts.values()))
        if bad_paths:
            print(f"Unexpected path formats: {len(bad_paths)} (e.g., {bad_paths[:3]})")

        example_clips = sorted(clip_frame_counts)[:3]
        print(f"Example clip_ids (verify child_id = token[1]): {example_clips}")

        print("\nPer-activity class clip & child counts:")
        print(f"  {'Activity Class':<30} {'Clips':>6} {'Children':>9} {'Frames':>8}")
        print("  " + "-" * 56)
        for cls in sorted(class_clips):
            marker = " <-- target" if cls in TARGET_MMASD_CLASSES else ""
            print(
                f"  {cls:<30} {len(class_clips[cls]):>6} "
                f"{len(class_children[cls]):>9} {len(class_frames[cls]):>8}{marker}"
            )

        # Sample frames from our two target classes for multi-person & occlusion audit.
        for cls in TARGET_MMASD_CLASSES:
            members = class_frames.get(cls, [])
            sample = deterministic_sample(members, frames_per_class)
            print(f"\nQuality audit for '{cls}' (deterministic sample of {len(sample)} frames):")
            if not sample:
                print("  (no frames found)")
                continue

            people_buckets: Counter[str] = Counter()
            joint_total: Counter[int] = Counter()
            joint_missing: Counter[int] = Counter()
            corrupt = 0
            x_min, x_max = float("inf"), float("-inf")
            y_min, y_max = float("inf"), float("-inf")

            for member in sample:
                try:
                    payload = json.loads(zf.read(member))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    corrupt += 1
                    continue

                people = payload.get("people", [])
                n_people = len(people)
                if n_people == 0:
                    people_buckets["0"] += 1
                    continue
                if n_people <= 2:
                    people_buckets[str(n_people)] += 1
                else:
                    people_buckets["3+"] += 1

                # Inspect people[0] only — note that in multi-person frames,
                # people[0] is NOT guaranteed to be the child!
                kp = people[0].get("pose_keypoints_2d", [])
                if len(kp) < 75:
                    continue

                for idx in LOWER_BODY_JOINTS:
                    # OpenPose JSON packs (x, y, confidence) flat with stride 3.
                    x, y, conf = kp[idx * 3], kp[idx * 3 + 1], kp[idx * 3 + 2]
                    joint_total[idx] += 1
                    if conf == 0.0:
                        joint_missing[idx] += 1
                    elif x != 0.0 or y != 0.0:
                        x_min = min(x_min, x)
                        x_max = max(x_max, x)
                        y_min = min(y_min, y)
                        y_max = max(y_max, y)

            for bucket in ("0", "1", "2", "3+"):
                cnt = people_buckets[bucket]
                pct = 100.0 * cnt / len(sample)
                print(f"  Frames with {bucket} person(s): {cnt:>3} ({pct:.1f}%)")
            if corrupt:
                print(f"  Corrupt/unreadable JSONs: {corrupt}")

            print("  people[0] lower-body missing-keypoint rate (conf == 0.0):")
            for idx, name in LOWER_BODY_JOINTS.items():
                tot = joint_total[idx]
                miss = joint_missing[idx]
                pct = (100.0 * miss / tot) if tot else 0.0
                print(f"    [{idx:>2}] {name:<7}: {miss:>3} / {tot:<3} ({pct:.1f}% missing)")

            if x_min < float("inf"):
                print(
                    f"  Visible coordinate range: "
                    f"x=[{x_min:.1f}, {x_max:.1f}], y=[{y_min:.1f}, {y_max:.1f}]"
                )


def main() -> None:
    explore_kdst(KDST_ZIP)
    explore_mmasd(MMASD_ZIP)


if __name__ == "__main__":
    main()
