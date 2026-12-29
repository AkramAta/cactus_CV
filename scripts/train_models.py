"""Train and evaluate child-wise models on K-DST Group B and MMASD skeletons.

Includes a controlled ``clip_duration_s`` ablation for both K-DST tasks:
  - Runs 5-fold child-wise CV WITH ``clip_duration_s`` (logged under ``ablations`` only).
  - Drops ``clip_duration_s`` and saves PURE-MOVEMENT models & plots as the official artifacts.

Produces:
  - models/trained/kdst_stance_binary.joblib   (Single Leg Stance, pure movement: Bad vs Good/Perfect)
  - models/trained/kdst_stance_3class.joblib   (Single Leg Stance, pure movement: Bad / Good / Perfect)
  - models/trained/kdst_jump_binary.joblib     (Jump pre-exp, pure movement — NOT enabled by default)
  - models/trained/kdst_jump_3class.joblib     (Jump pre-exp, pure movement — NOT enabled by default)
  - models/trained/mmasd_verifier.joblib       (Gate 1: tree_pose_tr / squat_sq / other; no clip_duration_s)
  - models/trained/evaluation_summary.json     (Full child-wise CV metrics + ablation table)
  - reports/figures/*.png                      (Pure-movement confusion matrices & feature importances)

Usage:
    .venv\\Scripts\\python.exe scripts/train_models.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

# Allow running directly without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.datasets import load_kdst_task, load_mmasd_clips
from cactus_cv.features import (
    extract_jump_features,
    extract_stance_features,
    extract_verifier_features,
)
from cactus_cv.modeling.train_eval import benchmark_and_save

KDST_ZIP = Path("data/raw/kdst/B_skel.zip")
MMASD_ZIP = Path("data/raw/mmasd/2D_openpose.zip")
MODELS_DIR = Path("models/trained")
FIGURES_DIR = Path("reports/figures")


def _extract_table(records, extractor) -> pd.DataFrame:
    rows = [extractor(r.frames) for r in records]
    return pd.DataFrame(rows)


def _print_summary(s: dict) -> None:
    print(f"\n--- {s['task_name']} ({s['n_samples']} clips, {s['n_unique_children']} children, {s['n_features']} features, {s['n_folds']}-fold child-wise CV) ---")
    print(f"Class distribution: {s['class_distribution']}")
    print(f"{'Model':<24} {'Macro-F1':>9} {'Bal-Acc':>9} {'Acc':>8} {'ROC-AUC':>8}")
    print("-" * 62)
    for m_name, m in s["all_models"].items():
        auc = m.get("roc_auc")
        auc_str = f"{auc:>8.4f}" if isinstance(auc, (int, float)) else f"{'n/a':>8}"
        star = " *" if m_name == s["selected_model"] else ""
        print(f"{m_name:<24} {m['macro_f1']:>9.4f} {m['balanced_accuracy']:>9.4f} {m['accuracy']:>8.4f} {auc_str}{star}")
    top3 = ", ".join(f"{t['feature']} ({t['importance']:.3f})" for t in s["top_features_rf"][:3])
    print(f"Top 3 RF features: {top3}")


def _compute_ablation_entry(with_dur: dict, without_dur: dict) -> dict:
    wm = with_dur["selected_metrics"]
    nm = without_dur["selected_metrics"]
    w_auc = wm.get("roc_auc")
    n_auc = nm.get("roc_auc")
    dur_imp = next(
        (t["importance"] for t in with_dur["top_features_rf"] if t["feature"] == "clip_duration_s"),
        None,
    )
    entry = {
        "task_name": without_dur["task_name"],
        "removed_feature": "clip_duration_s",
        "clip_duration_rf_importance_with": dur_imp,
        "with_clip_duration": {
            "n_features": with_dur["n_features"],
            "selected_model": with_dur["selected_model"],
            "macro_f1": wm["macro_f1"],
            "balanced_accuracy": wm["balanced_accuracy"],
            "accuracy": wm["accuracy"],
            "roc_auc": w_auc,
            "top_features_rf": with_dur["top_features_rf"][:5],
        },
        "without_clip_duration": {
            "n_features": without_dur["n_features"],
            "selected_model": without_dur["selected_model"],
            "macro_f1": nm["macro_f1"],
            "balanced_accuracy": nm["balanced_accuracy"],
            "accuracy": nm["accuracy"],
            "roc_auc": n_auc,
            "top_features_rf": without_dur["top_features_rf"][:5],
        },
        "delta_macro_f1": round(nm["macro_f1"] - wm["macro_f1"], 4),
        "delta_balanced_accuracy": round(nm["balanced_accuracy"] - wm["balanced_accuracy"], 4),
        "delta_accuracy": round(nm["accuracy"] - wm["accuracy"], 4),
        "delta_roc_auc": round(n_auc - w_auc, 4) if (isinstance(w_auc, (int, float)) and isinstance(n_auc, (int, float))) else None,
    }
    return entry


def _print_ablation_table(ablations: dict[str, dict]) -> None:
    print("\n=== ABLATION: Removing clip_duration_s (shortcut check, 5-fold child-wise CV) ===")
    print(f"{'Task':<22} {'With F1':>8} {'NoDur F1':>9} {'Delta F1':>9} {'With AUC':>9} {'NoDur AUC':>10} {'Delta AUC':>10} {'Dur Imp':>8}")
    print("-" * 92)
    for task, a in ablations.items():
        w = a["with_clip_duration"]
        n = a["without_clip_duration"]
        w_auc = f"{w['roc_auc']:>9.4f}" if isinstance(w["roc_auc"], (int, float)) else f"{'n/a':>9}"
        n_auc = f"{n['roc_auc']:>10.4f}" if isinstance(n["roc_auc"], (int, float)) else f"{'n/a':>10}"
        d_auc = f"{a['delta_roc_auc']:>+10.4f}" if isinstance(a["delta_roc_auc"], (int, float)) else f"{'n/a':>10}"
        imp = f"{a['clip_duration_rf_importance_with']:>8.4f}" if isinstance(a["clip_duration_rf_importance_with"], (int, float)) else f"{'n/a':>8}"
        print(
            f"{task:<22} {w['macro_f1']:>8.4f} {n['macro_f1']:>9.4f} {a['delta_macro_f1']:>+9.4f} "
            f"{w_auc} {n_auc} {d_auc} {imp}"
        )


def main() -> None:
    t0 = time.monotonic()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries: dict[str, dict] = {}
    ablations: dict[str, dict] = {}

    # 1. K-DST Task 1: Standing on one leg for 3 sec (Single Leg Stance)
    print("[1/3] Loading K-DST Group B Task 1 (Single Leg Stance > 3s)...")
    stance_records = load_kdst_task(KDST_ZIP, task_id="1", min_frames=15, fps=30.0)
    X_stance_full = _extract_table(stance_records, extract_stance_features)
    X_stance_pure = X_stance_full.drop(columns=["clip_duration_s"])
    g_stance = np.array([r.child_id for r in stance_records])

    y_stance_bin = np.array([r.binary_correct for r in stance_records])
    s_stance_bin_with = benchmark_and_save(
        X_stance_full, y_stance_bin, g_stance,
        task_name="kdst_stance_binary",
        class_display_names={0: "Bad", 1: "Good/Perfect"},
        model_save_path=None,
        figures_dir=None,
        dataset_source="K-DST Group B Task 1 (CC0 1.0)",
        notes="Ablation baseline WITH clip_duration_s (not saved).",
        save_artifacts=False,
    )
    s_stance_bin = benchmark_and_save(
        X_stance_pure, y_stance_bin, g_stance,
        task_name="kdst_stance_binary",
        class_display_names={0: "Bad", 1: "Good/Perfect"},
        model_save_path=MODELS_DIR / "kdst_stance_binary.joblib",
        figures_dir=FIGURES_DIR,
        dataset_source="K-DST Group B Task 1 (CC0 1.0)",
        notes="Pure-movement model (clip_duration_s excluded after ablation). Binary collapse: Bad (0) vs Good/Perfect (1). Child-wise CV across all 3 views.",
    )
    all_summaries["kdst_stance_binary"] = s_stance_bin
    ablations["kdst_stance_binary"] = _compute_ablation_entry(s_stance_bin_with, s_stance_bin)
    _print_summary(s_stance_bin)

    lbl_map_3 = {"Bad": 0, "Good": 1, "Perfect": 2}
    y_stance_3 = np.array([lbl_map_3[r.label_str] for r in stance_records])
    s_stance_3_with = benchmark_and_save(
        X_stance_full, y_stance_3, g_stance,
        task_name="kdst_stance_3class",
        class_display_names={0: "Bad", 1: "Good", 2: "Perfect"},
        model_save_path=None,
        figures_dir=None,
        dataset_source="K-DST Group B Task 1 (CC0 1.0)",
        notes="Ablation baseline WITH clip_duration_s (not saved).",
        save_artifacts=False,
    )
    s_stance_3 = benchmark_and_save(
        X_stance_pure, y_stance_3, g_stance,
        task_name="kdst_stance_3class",
        class_display_names={0: "Bad", 1: "Good", 2: "Perfect"},
        model_save_path=MODELS_DIR / "kdst_stance_3class.joblib",
        figures_dir=FIGURES_DIR,
        dataset_source="K-DST Group B Task 1 (CC0 1.0)",
        notes="Pure-movement model (clip_duration_s excluded after ablation). 3-class ordinal expert labels: Bad / Good / Perfect.",
    )
    all_summaries["kdst_stance_3class"] = s_stance_3
    ablations["kdst_stance_3class"] = _compute_ablation_entry(s_stance_3_with, s_stance_3)
    _print_summary(s_stance_3)

    # 2. K-DST Task 3: Big jump with feet together (pre-experiment; NOT enabled by default in live scoring)
    print("\n[2/3] Loading K-DST Group B Task 3 (Big Jump w/ Feet Together)...")
    jump_records = load_kdst_task(KDST_ZIP, task_id="3", min_frames=15, fps=30.0)
    X_jump_full = _extract_table(jump_records, extract_jump_features)
    X_jump_pure = X_jump_full.drop(columns=["clip_duration_s"])
    g_jump = np.array([r.child_id for r in jump_records])

    y_jump_bin = np.array([r.binary_correct for r in jump_records])
    s_jump_bin_with = benchmark_and_save(
        X_jump_full, y_jump_bin, g_jump,
        task_name="kdst_jump_binary",
        class_display_names={0: "Bad", 1: "Good/Perfect"},
        model_save_path=None,
        figures_dir=None,
        dataset_source="K-DST Group B Task 3 (CC0 1.0)",
        notes="Ablation baseline WITH clip_duration_s (not saved).",
        save_artifacts=False,
    )
    s_jump_bin = benchmark_and_save(
        X_jump_pure, y_jump_bin, g_jump,
        task_name="kdst_jump_binary",
        class_display_names={0: "Bad", 1: "Good/Perfect"},
        model_save_path=MODELS_DIR / "kdst_jump_binary.joblib",
        figures_dir=FIGURES_DIR,
        dataset_source="K-DST Group B Task 3 (CC0 1.0)",
        notes="PRE-EXPERIMENT ONLY (not ready for live scoring; disabled by default). Pure-movement features (clip_duration_s excluded). K-DST long jump != repeated Jump in Place.",
    )
    all_summaries["kdst_jump_binary"] = s_jump_bin
    ablations["kdst_jump_binary"] = _compute_ablation_entry(s_jump_bin_with, s_jump_bin)
    _print_summary(s_jump_bin)

    y_jump_3 = np.array([lbl_map_3[r.label_str] for r in jump_records])
    s_jump_3_with = benchmark_and_save(
        X_jump_full, y_jump_3, g_jump,
        task_name="kdst_jump_3class",
        class_display_names={0: "Bad", 1: "Good", 2: "Perfect"},
        model_save_path=None,
        figures_dir=None,
        dataset_source="K-DST Group B Task 3 (CC0 1.0)",
        notes="Ablation baseline WITH clip_duration_s (not saved).",
        save_artifacts=False,
    )
    s_jump_3 = benchmark_and_save(
        X_jump_pure, y_jump_3, g_jump,
        task_name="kdst_jump_3class",
        class_display_names={0: "Bad", 1: "Good", 2: "Perfect"},
        model_save_path=MODELS_DIR / "kdst_jump_3class.joblib",
        figures_dir=FIGURES_DIR,
        dataset_source="K-DST Group B Task 3 (CC0 1.0)",
        notes="PRE-EXPERIMENT ONLY. Pure-movement features (clip_duration_s excluded). 3-class ordinal expert labels on K-DST big jump.",
    )
    all_summaries["kdst_jump_3class"] = s_jump_3
    ablations["kdst_jump_3class"] = _compute_ablation_entry(s_jump_3_with, s_jump_3)
    _print_summary(s_jump_3)

    # 3. MMASD Gate 1 Exercise Verifier (Activity labels ONLY — never correctness! Already excludes clip_duration_s)
    print("\n[3/3] Loading MMASD 2D OpenPose clips (Gate 1 Exercise Verifier)...")
    mmasd_records = load_mmasd_clips(
        MMASD_ZIP,
        target_classes=("tree_pose_tr", "squat_sq"),
        max_other_clips_per_class=25,
        max_frames_per_clip=90,
        fps=30.0,
    )
    X_mmasd = _extract_table(mmasd_records, extract_verifier_features)
    assert "clip_duration_s" not in X_mmasd.columns
    g_mmasd = np.array([r.child_id for r in mmasd_records])
    y_mmasd = np.array([r.label_str for r in mmasd_records])

    s_mmasd = benchmark_and_save(
        X_mmasd, y_mmasd, g_mmasd,
        task_name="mmasd_verifier",
        class_display_names={
            "tree_pose_tr": "Tree Pose",
            "squat_sq": "Squat",
            "other": "Other Activity",
        },
        model_save_path=MODELS_DIR / "mmasd_verifier.joblib",
        figures_dir=FIGURES_DIR,
        dataset_source="MMASD 2D OpenPose (confirm license before commercial use)",
        notes="Gate 1 ACTIVITY VERIFICATION ONLY (not correctness). Already excludes clip_duration_s. 95-99% multi-person frames tracked heuristically.",
    )
    all_summaries["mmasd_verifier"] = s_mmasd
    _print_summary(s_mmasd)

    all_summaries["ablations"] = ablations
    _print_ablation_table(ablations)

    summary_path = MODELS_DIR / "evaluation_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.1f}s! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
