"""Train a supervised Squat correctness classifier on specialist-labeled videos.

NOTE:
  MMASD ``squat_sq`` clips provide ACTIVITY labels only — they CANNOT be used
  as correct/incorrect labels. This script requires your OWN specialist-labeled
  Squat recordings (see ``data/own/squat_metadata_template.csv``).

  Optionally, pass ``--compare-mmasd`` to compute a domain-shift diagnostic
  comparing feature distributions (mean, std, median, SMD) between your Squat
  recordings and MMASD ``squat_sq`` (102 clips, 11 children).

Output (when training runs):
  - models/trained/own_squat_binary.joblib   (auto-loaded by HybridAssessor!)
  - models/trained/own_squat_summary.json    (child-wise CV metrics + optional MMASD shift)
  - reports/figures/own_squat_binary_*.png   (confusion matrix & feature importances)

Usage:
    .venv\\Scripts\\python.exe scripts/train_own_squat.py ^
        --metadata data/own/squat_metadata.csv ^
        --compare-mmasd
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.datasets import load_mmasd_clips, load_own_dataset_metadata
from cactus_cv.features import extract_squat_features
from cactus_cv.filters import PoseSmoother
from cactus_cv.modeling.train_eval import benchmark_and_save
from cactus_cv.person_tracker import ChildSkeletonTracker
from cactus_cv.pose_estimator import MediaPipePoseEstimator
from cactus_cv.video_io import FrameSource

LABEL_MAP: dict[str, int] = {
    "correct": 1,
    "good": 1,
    "perfect": 1,
    "proper": 1,
    "1": 1,
    "incorrect": 0,
    "bad": 0,
    "improper": 0,
    "0": 0,
}

DEFAULT_MODELS_DIR = Path("models/trained")
DEFAULT_FIGURES_DIR = Path("reports/figures")
DEFAULT_MMASD_ZIP = Path("data/raw/mmasd/2D_openpose.zip")


def _extract_video_squat_features(
    video_path: Path,
    estimator: MediaPipePoseEstimator,
    max_frames: int | None = None,
) -> dict[str, float]:
    """Extract Squat features via unified FrameSource + ChildSkeletonTracker + PoseSmoother."""
    tracker = ChildSkeletonTracker(prefer_smaller_person=True)
    smoother = PoseSmoother()
    frames = []
    if hasattr(estimator, "reset_tracking_gap"):
        estimator.reset_tracking_gap()
    with FrameSource(video_path, max_frames=max_frames) as src:
        for frame_bgr, ts, _ in src.frames():
            candidates = estimator.detect(frame_bgr, ts)
            selected, _ = tracker.select(candidates)
            if selected is not None:
                frames.append(smoother.smooth(selected))
    if len(frames) < 5:
        raise ValueError(f"Too few detected pose frames ({len(frames)}) in {video_path}")
    return extract_squat_features(frames)


def _compute_mmasd_domain_shift(
    own_df: pd.DataFrame,
    mmasd_zip: Path,
    max_frames_per_clip: int = 90,
) -> dict[str, dict[str, float | None]]:
    """Compare own Squat features against MMASD squat_sq (activity-only reference).

    Reports Standardized Mean Difference (SMD = (mean_own - mean_mmasd) / pooled_std)
    to flag camera-angle, resolution, or population shift before deployment.
    """
    if not mmasd_zip.exists():
        raise FileNotFoundError(f"MMASD archive not found: {mmasd_zip}")

    records = load_mmasd_clips(
        mmasd_zip,
        target_classes=("squat_sq",),
        max_other_clips_per_class=0,
        max_frames_per_clip=max_frames_per_clip,
        fps=30.0,
    )
    sq_records = [r for r in records if r.activity_class == "squat_sq"]
    mmasd_rows = [extract_squat_features(r.frames) for r in sq_records]
    mmasd_df = pd.DataFrame(mmasd_rows)

    shift: dict[str, dict[str, float | None]] = {}
    for col in own_df.columns:
        if col not in mmasd_df.columns:
            continue
        a = own_df[col].dropna().to_numpy(dtype=np.float64)
        b = mmasd_df[col].dropna().to_numpy(dtype=np.float64)
        if len(a) < 2 or len(b) < 2:
            shift[col] = {
                "own_median": round(float(np.median(a)), 4) if len(a) else None,
                "mmasd_median": round(float(np.median(b)), 4) if len(b) else None,
                "smd": None,
            }
            continue
        pooled_std = float(np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1))))
        smd = (float(np.mean(a)) - float(np.mean(b))) / pooled_std if pooled_std > 1e-8 else 0.0
        shift[col] = {
            "own_mean": round(float(np.mean(a)), 4),
            "own_std": round(float(np.std(a, ddof=1)), 4),
            "mmasd_mean": round(float(np.mean(b)), 4),
            "mmasd_std": round(float(np.std(b, ddof=1)), 4),
            "smd": round(smd, 4),
        }
    return {
        "mmasd_n_clips": len(sq_records),
        "mmasd_n_children": len({r.child_id for r in sq_records}),
        "features": shift,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a supervised Squat correctness classifier from specialist-labeled videos."
    )
    p.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Path to specialist-labeled Squat CSV (template: data/own/squat_metadata_template.csv).",
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Output directory for own_squat_binary.joblib and summary JSON.",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for confusion matrix and feature-importance PNGs.",
    )
    p.add_argument(
        "--include-duration",
        action="store_true",
        help="Include rep_duration_s as a feature (default: EXCLUDED to avoid length shortcuts).",
    )
    p.add_argument(
        "--compare-mmasd",
        action="store_true",
        help="Compute feature domain-shift diagnostics vs. MMASD squat_sq (activity-only reference).",
    )
    p.add_argument(
        "--mmasd-zip",
        type=Path,
        default=DEFAULT_MMASD_ZIP,
        help="Path to MMASD 2D_openpose.zip (used with --compare-mmasd).",
    )
    p.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of child-wise StratifiedGroupKFold splits (capped by unique children).",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame cap per video for faster dry runs.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_own_dataset_metadata(args.metadata)
    if not rows:
        raise SystemExit(f"No rows found in {args.metadata}")

    required_cols = {"clip_id", "child_id", "video_path", "specialist_label"}
    missing = required_cols - set(rows[0].keys())
    if missing:
        raise SystemExit(
            f"Metadata CSV is missing required columns: {sorted(missing)}. "
            "See data/own/squat_metadata_template.csv for the expected schema."
        )

    sq_rows = [
        r for r in rows
        if r.get("exercise_type", "squat").strip().lower() in ("squat", "sq", "")
    ]
    if not sq_rows:
        raise SystemExit("No squat rows found in metadata CSV.")

    feature_dicts: list[dict[str, float]] = []
    labels: list[int] = []
    child_ids: list[str] = []

    estimator = MediaPipePoseEstimator()
    try:
        for idx, r in enumerate(sq_rows, start=1):
            raw_lbl = r["specialist_label"].strip().lower()
            if raw_lbl not in LABEL_MAP:
                print(f"[skip] {r['clip_id']}: unrecognized specialist_label={r['specialist_label']!r}")
                continue
            vid_path = Path(r["video_path"].strip())
            if not vid_path.is_absolute():
                candidate = args.metadata.parent / vid_path
                if candidate.exists():
                    vid_path = candidate
            if not vid_path.exists():
                raise FileNotFoundError(f"Video not found for {r['clip_id']}: {vid_path}")
            print(f"[{idx}/{len(sq_rows)}] Extracting pose & squat features: {r['clip_id']} ({vid_path.name})")
            feats = _extract_video_squat_features(vid_path, estimator, max_frames=args.max_frames)
            feature_dicts.append(feats)
            labels.append(LABEL_MAP[raw_lbl])
            child_ids.append(r["child_id"].strip())
    finally:
        estimator.close()

    if len(feature_dicts) < 10:
        raise SystemExit(
            f"Only {len(feature_dicts)} valid labeled Squat clips found; "
            "collect more specialist-labeled clips across multiple children before training."
        )

    X_df = pd.DataFrame(feature_dicts)
    if not args.include_duration and "rep_duration_s" in X_df.columns:
        X_df = X_df.drop(columns=["rep_duration_s"])

    y = np.array(labels, dtype=np.int64)
    groups = np.array(child_ids)
    n_children = len(set(child_ids))
    if n_children < 2:
        raise SystemExit("Need at least 2 unique children for leak-free child-wise CV.")
    if len(set(labels)) < 2:
        raise SystemExit("Need both correct (1) and incorrect (0) specialist labels to train a binary classifier.")

    summary = benchmark_and_save(
        X_df,
        y,
        groups,
        task_name="own_squat_binary",
        class_display_names={0: "Incorrect", 1: "Correct"},
        model_save_path=args.models_dir / "own_squat_binary.joblib",
        figures_dir=args.figures_dir,
        dataset_source=f"Own specialist-labeled Squat CSV ({args.metadata.name})",
        notes=(
            "Supervised Squat correctness classifier trained ONLY on specialist-labeled recordings. "
            f"rep_duration_s included={args.include_duration}. "
            "MMASD squat_sq is used only for optional domain-shift diagnostics (activity labels only)."
        ),
        n_splits=args.n_splits,
    )

    if args.compare_mmasd:
        print("\nComputing domain-shift diagnostic vs. MMASD squat_sq (activity-only reference)...")
        summary["mmasd_domain_shift"] = _compute_mmasd_domain_shift(X_df, args.mmasd_zip)

    out_json = args.models_dir / "own_squat_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = summary["selected_metrics"]
    print(f"\nTrained own_squat_binary ({summary['n_samples']} clips, {summary['n_unique_children']} children)")
    print(f"Selected model: {summary['selected_model']}")
    print(f"Child-wise CV  Macro-F1={m['macro_f1']:.4f}  Bal-Acc={m['balanced_accuracy']:.4f}  Acc={m['accuracy']:.4f}  ROC-AUC={m.get('roc_auc')}")
    print(f"Saved model to: {args.models_dir / 'own_squat_binary.joblib'} (auto-loaded by HybridAssessor)")
    print(f"Saved summary to: {out_json}")


if __name__ == "__main__":
    main()
