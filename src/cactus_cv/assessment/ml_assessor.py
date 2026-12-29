"""Hybrid ML + Biomechanical Rules assessor with V1.0 hard-constraint gating.

Key V1.0 safety & scientific rules:
  1. **Hard constraints are non-overridable:** ML similarity probabilities can
     NEVER turn a failed mandatory completion check (e.g. Stance hold < 3.0 s)
     into a passing verdict.
  2. **Jump in Place defaults to transparent rules (`use_jump_sequence_ml=False`):**
     The K-DST Task 3 ``MS-TCN-BiGRU`` model (``0.8578`` ROC-AUC) was trained on
     *Forward Big Jump*, not repeated *Jump in Place*, so it is opt-in
     experimental only until labeled Jump-in-Place videos are collected.
  3. **Single-row RF latency fix:** Forces ``n_jobs=1`` on loaded
     ``RandomForestClassifier`` instances to avoid multi-core dispatch overhead
     (cuts inference from ~66 ms to ~2 ms).
  4. **Strict Gate 1 MMASD fallback:** Raises confidence bar to ``>= 0.70`` when
     rule motion triggers fail, preventing false verification on idle frames.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from cactus_cv.assessment.rules import assess_by_rules_detailed, verify_exercise_rules
from cactus_cv.schema import PoseFrame

logger = logging.getLogger(__name__)

TRAINED_MODELS_DIR = Path("models/trained")

MODEL_FILES: dict[str, str] = {
    "single_leg_stance": "kdst_stance_binary.joblib",
    "squat": "own_squat_binary.joblib",
}

EXPERIMENTAL_MODEL_FILES: dict[str, str] = {
    "jump_in_place": "kdst_jump_binary.joblib",
}

JUMP_SEQUENCE_MODEL_FILE = "kdst_jump_mstcn_bigru.pt"
VERIFIER_MODEL_FILE = "mmasd_verifier.joblib"


def _load_bundle(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    bundle = joblib.load(path)
    # Single-row live inference is ~30x faster without joblib multi-core pool dispatch.
    model = bundle.get("model")
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        clf = model.named_steps["clf"]
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
    return bundle


def _predict_row(bundle: dict[str, Any], features: dict[str, float]) -> tuple[Any, dict[Any, float]]:
    feat_names: list[str] = bundle["feature_names"]
    row = np.array(
        [[features.get(name, math.nan) for name in feat_names]],
        dtype=np.float64,
    )
    model = bundle["model"]
    pred = model.predict(row)[0]
    probs: dict[Any, float] = {}
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(row)[0]
        for cls, p in zip(bundle["classes"], raw):
            probs[cls] = float(p)
    return pred, probs


class HybridAssessor:
    """Combines transparent biomechanical rules with verified ML models (when valid)."""

    def __init__(
        self,
        models_dir: str | Path = TRAINED_MODELS_DIR,
        cfg: dict[str, Any] | None = None,
        use_experimental_jump_ml: bool = False,
        use_jump_sequence_ml: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.cfg = cfg
        self.use_experimental_jump_ml = use_experimental_jump_ml
        self.use_jump_sequence_ml = use_jump_sequence_ml
        self.correctness_bundles: dict[str, dict[str, Any]] = {}
        for ex, filename in MODEL_FILES.items():
            bundle = _load_bundle(self.models_dir / filename)
            if bundle is not None:
                self.correctness_bundles[ex] = bundle
                logger.info("Loaded ML bundle for %s: %s", ex, filename)
        if use_experimental_jump_ml:
            for ex, filename in EXPERIMENTAL_MODEL_FILES.items():
                bundle = _load_bundle(self.models_dir / filename)
                if bundle is not None:
                    self.correctness_bundles[ex] = bundle
                    logger.warning("Loaded EXPERIMENTAL tabular Jump baseline: %s", filename)
        self.verifier_bundle = _load_bundle(self.models_dir / VERIFIER_MODEL_FILE)

        self.jump_seq_predictor: Any = None
        seq_path = self.models_dir / JUMP_SEQUENCE_MODEL_FILE
        if use_jump_sequence_ml and seq_path.exists():
            from cactus_cv.modeling.sequence_models import JumpSequencePredictor
            self.jump_seq_predictor = JumpSequencePredictor.load(seq_path)
            logger.warning("Loaded EXPERIMENTAL Jump MS-TCN-BiGRU sequence model: %s", seq_path.name)

    def get_active_mode(self, exercise: str) -> str:
        """Single source of truth for runtime mode reported by API, GUI & pipeline."""
        if exercise == "jump_in_place" and self.jump_seq_predictor is not None:
            return "hybrid_sequence_ml_and_rules"
        if exercise in self.correctness_bundles:
            return "hybrid_ml_and_rules"
        return "biomechanical_rules"

    def verify_exercise(
        self,
        exercise: str,
        exercise_features: dict[str, float],
        verifier_features: dict[str, float] | None = None,
    ) -> tuple[bool, str]:
        """Gate 1 check combining interpretable rule check + strict MMASD verifier."""
        rule_ok, rule_msg = verify_exercise_rules(exercise, exercise_features, self.cfg)
        if rule_ok:
            return True, rule_msg

        target_mmasd_map = {
            "single_leg_stance": "tree_pose_tr",
            "squat": "squat_sq",
        }
        if (
            self.verifier_bundle is not None
            and verifier_features is not None
            and exercise in target_mmasd_map
        ):
            target_cls = target_mmasd_map[exercise]
            _, probs = _predict_row(self.verifier_bundle, verifier_features)
            conf = probs.get(target_cls, 0.0)
            if conf >= 0.70:
                return (
                    True,
                    f"Verified via MMASD activity classifier ({conf:.0%} confidence; motion rule borderline).",
                )

        return False, rule_msg

    def assess_correctness_detailed(
        self,
        exercise: str,
        features: dict[str, float],
        frames: list[PoseFrame] | None = None,
    ) -> tuple[bool, float, dict[str, float], list[str], str, float | None, bool, list[str], float, str]:
        """Return full V1.0 verdict including hard constraints & data quality."""
        (
            rule_ok,
            rule_score,
            clean_metrics,
            feedback,
            hard_ok,
            failed_constraints,
            data_quality,
            reliability,
        ) = assess_by_rules_detailed(exercise, features, self.cfg)

        # Optional experimental Jump sequence model (disabled by default in V1.0).
        if (
            exercise == "jump_in_place"
            and self.jump_seq_predictor is not None
            and frames is not None
            and len(frames) >= 10
        ):
            ml_prob = float(self.jump_seq_predictor.predict_proba(frames))
            combined_score = round(0.60 * rule_score + 0.40 * (ml_prob * 100.0), 1)
            th = float(self.jump_seq_predictor.decision_threshold)
            is_correct = hard_ok and combined_score >= 60.0 and ml_prob >= th
            if not hard_ok:
                combined_score = min(combined_score, 59.0)
                feedback.append(
                    "Mandatory requirement not met — ML similarity cannot override failed completion criteria."
                )
            feedback.append(
                f"Experimental ML similarity (MS-TCN-BiGRU, K-DST Forward Jump): "
                f"{ml_prob * 100.0:.0f}% (validate on own Jump-in-Place videos)."
            )
            return (
                is_correct,
                combined_score,
                clean_metrics,
                feedback,
                "hybrid_sequence_ml_and_rules",
                round(ml_prob, 4),
                hard_ok,
                failed_constraints,
                data_quality,
                reliability,
            )

        bundle = self.correctness_bundles.get(exercise)
        if bundle is None:
            if exercise == "squat":
                feedback.append(
                    "Note: Squat uses transparent biomechanical rules until "
                    "specialist-labeled Squat videos are trained via scripts/train_own_squat.py."
                )
            elif exercise == "jump_in_place":
                feedback.append(
                    "Note: Jump in Place uses transparent biomechanical rules by default in V1.0 "
                    "(K-DST Task 3 ML models trained on Forward Big Jump are disabled by default)."
                )
            return (
                rule_ok,
                rule_score,
                clean_metrics,
                feedback,
                "biomechanical_rules",
                None,
                hard_ok,
                failed_constraints,
                data_quality,
                reliability,
            )

        _, probs = _predict_row(bundle, features)
        ml_prob = probs.get(1, None)
        if ml_prob is None:
            return (
                rule_ok,
                rule_score,
                clean_metrics,
                feedback,
                "biomechanical_rules",
                None,
                hard_ok,
                failed_constraints,
                data_quality,
                reliability,
            )

        combined_score = round(0.60 * rule_score + 0.40 * (ml_prob * 100.0), 1)
        is_correct = hard_ok and combined_score >= 60.0 and ml_prob >= 0.45
        if not hard_ok:
            combined_score = min(combined_score, 59.0)
            feedback.append(
                "Mandatory requirement not met — ML similarity cannot override failed completion criteria."
            )
        src_label = "own specialist-labeled" if exercise == "squat" else "K-DST trained"
        feedback.append(
            f"ML similarity confidence ({src_label}): {ml_prob * 100.0:.0f}% proper execution."
        )
        return (
            is_correct,
            combined_score,
            clean_metrics,
            feedback,
            "hybrid_ml_and_rules",
            round(ml_prob, 4),
            hard_ok,
            failed_constraints,
            data_quality,
            reliability,
        )

    def assess_correctness(
        self,
        exercise: str,
        features: dict[str, float],
        frames: list[PoseFrame] | None = None,
    ) -> tuple[bool, float, dict[str, float], list[str], str, float | None]:
        """Backwards-compatible 6-tuple wrapper around ``assess_correctness_detailed``."""
        ok, score, metrics, fb, mode, prob, *_ = self.assess_correctness_detailed(
            exercise, features, frames=frames
        )
        return ok, score, metrics, fb, mode, prob
