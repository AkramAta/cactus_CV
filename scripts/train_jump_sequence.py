"""Train and evaluate the duration-free MS-TCN-BiGRU Jump sequence model.

Compares directly against the old 10-feature Random Forest baseline (no
``clip_duration_s``) on the EXACT same 5-fold child-wise splits.

Produces:
  - models/trained/kdst_jump_mstcn_bigru.pt
  - reports/figures/kdst_jump_mstcn_bigru_confusion_matrix.png
  - reports/figures/kdst_jump_roc_comparison.png
  - Updates models/trained/evaluation_summary.json["kdst_jump_mstcn_bigru"]

Usage:
    .venv\\Scripts\\python.exe scripts/train_jump_sequence.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.datasets import load_kdst_task
from cactus_cv.features import extract_jump_features
from cactus_cv.modeling.sequence_models import train_eval_jump_sequence_cv
from cactus_cv.modeling.splits import make_child_wise_folds
from cactus_cv.modeling.train_eval import build_candidate_models

KDST_ZIP = Path("data/raw/kdst/B_skel.zip")
MODELS_DIR = Path("models/trained")
FIGURES_DIR = Path("reports/figures")
SUMMARY_JSON = MODELS_DIR / "evaluation_summary.json"
OUT_MODEL = MODELS_DIR / "kdst_jump_mstcn_bigru.pt"


def _compute_rf_baseline_oof(records) -> tuple[np.ndarray, float]:
    """Recompute the 10-feature pure-movement RF OOF probabilities on identical folds."""
    y = np.array([r.binary_correct for r in records], dtype=np.int64)
    g = np.array([r.child_id for r in records])
    X_df = pd.DataFrame([extract_jump_features(r.frames) for r in records])
    if "clip_duration_s" in X_df.columns:
        X_df = X_df.drop(columns=["clip_duration_s"])
    X = X_df.to_numpy(dtype=np.float64)

    folds = make_child_wise_folds(g, y, n_splits=5, random_state=42)
    rf_pipe = build_candidate_models(random_state=42)["random_forest"]
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        est = clone(rf_pipe)
        est.fit(X[tr], y[tr])
        oof[va] = est.predict_proba(X[va])[:, 1]
    return oof, float(roc_auc_score(y, oof))


def main() -> None:
    t0 = time.monotonic()
    print("[1/3] Loading K-DST Group B Task 3 (Big Jump w/ Feet Together)...")
    records = load_kdst_task(KDST_ZIP, task_id="3", min_frames=15, fps=30.0)
    print(f"Loaded {len(records)} clips from {len({r.child_id for r in records})} children.")

    print("[2/3] Computing 10-feature RF baseline OOF ROC curve (identical folds, no clip_duration_s)...")
    p_rf, auc_rf = _compute_rf_baseline_oof(records)
    print(f"RF 10-feature baseline ROC-AUC = {auc_rf:.4f}")

    print("[3/3] Training 2-seed MS-TCN-BiGRU + Temporal Attention (5-fold child-wise CV, Mirror TTA)...")
    summary, _ = train_eval_jump_sequence_cv(
        records,
        model_save_path=OUT_MODEL,
        figures_dir=FIGURES_DIR,
        p_rf_baseline=p_rf,
        seeds=(100, 200),
        epochs=30,
        n_splits=5,
        seq_len=64,
    )

    # Preserve all existing keys & ablations in evaluation_summary.json
    if SUMMARY_JSON.exists():
        all_data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    else:
        all_data = {}
    all_data["kdst_jump_mstcn_bigru"] = summary
    SUMMARY_JSON.write_text(json.dumps(all_data, indent=2), encoding="utf-8")

    m = summary["selected_metrics"]
    print("\n=== K-DST JUMP: OLD 10-FEAT RF vs. NEW MS-TCN-BiGRU (NO clip_duration_s) ===")
    print(f"Old RF (10 feat)      : ROC-AUC = {auc_rf:.4f}  | Macro-F1 = 0.5784 | Bad recall = 37/180 (20.6%)")
    print(
        f"New MS-TCN-BiGRU (2s) : ROC-AUC = {m['roc_auc']:.4f}  | "
        f"Nested Macro-F1 = {m['macro_f1']:.4f} | Bal-Acc = {m['balanced_accuracy']:.4f} | "
        f"Acc = {m['accuracy']:.4f} | Bad recall = {m['bad_caught']}/{m['bad_total']} ({m['bad_recall']*100:.1f}%)"
    )
    print(f"Per-camera AUC        : {m['per_camera_auc']}")
    print(f"3-Cam trial fusion AUC: {m['trial_3cam_fusion_auc']:.4f}")
    print(f"Corr w/ clip_duration : {summary['corr_with_clip_duration']:+.4f}")
    print(f"Decision threshold    : {summary['decision_threshold']:.4f} (median of 5 nested fold thresholds)")
    print(f"Saved checkpoint      : {OUT_MODEL} ({OUT_MODEL.stat().st_size:,} bytes)")
    print(f"Done in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()
