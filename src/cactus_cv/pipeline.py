"""End-to-end 3-Gate Exercise Assessment Pipeline (live frame & offline video).

Gate 0: Readiness & Child Isolation (visibility check + ChildSkeletonTracker + One-Euro smoothing)
Gate 1: Exercise Verification (is the child actually attempting the selected exercise?)
Gate 2: Correctness Assessment & Scoring (hybrid ML + transparent biomechanical rubric)
"""

from __future__ import annotations

from pathlib import Path
import logging
import threading
from typing import Any

import cv2
import numpy as np

from cactus_cv.assessment.ml_assessor import HybridAssessor, TRAINED_MODELS_DIR
from cactus_cv.assessment.rules import DEFAULT_CONFIG_PATH, load_exercise_config
from cactus_cv.features import extract_features_for_exercise, extract_verifier_features
from cactus_cv.filters import PoseSmoother
from cactus_cv.person_tracker import ChildSkeletonTracker, check_readiness
from cactus_cv.pose_estimator import (
    DEFAULT_MODEL_PATH,
    FALLBACK_MODEL_PATH,
    MediaPipePoseEstimator,
    draw_skeleton,
)
from cactus_cv.schema import AssessmentResult, PoseFrame, ReadinessStatus, SUPPORTED_EXERCISES
from cactus_cv.video_io import FrameSource

logger = logging.getLogger(__name__)


class ExerciseAssessmentPipeline:
    """Unified, thread-safe pipeline supporting both live cameras and recorded videos."""

    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        pose_model_path: str | Path | None = None,
        models_dir: str | Path = TRAINED_MODELS_DIR,
        use_jump_sequence_ml: bool = False,
    ) -> None:
        self.cfg = load_exercise_config(config_path)
        self.pose_cfg = self.cfg.get("pose", {})
        cfg_model = self.pose_cfg.get("model_path", DEFAULT_MODEL_PATH)
        cfg_fallback = self.pose_cfg.get("fallback_model_path", FALLBACK_MODEL_PATH)
        self.pose_model_path = Path(pose_model_path if pose_model_path is not None else cfg_model)
        self.pose_fallback_path = Path(cfg_fallback)
        filter_cfg = self.cfg.get("filters", {}).get("one_euro", {})

        self.min_visibility = float(self.pose_cfg.get("min_visibility", 0.35))
        self.tracker = ChildSkeletonTracker(prefer_smaller_person=True)
        self.smoother = PoseSmoother(
            min_cutoff=float(filter_cfg.get("min_cutoff", 0.80)),
            beta=float(filter_cfg.get("beta", 0.015)),
            d_cutoff=float(filter_cfg.get("d_cutoff", 1.0)),
            min_vis=min(self.min_visibility, 0.30),
            deadband_px=float(filter_cfg.get("deadband_px", 1.5)),
            max_jump_torso_ratio=float(filter_cfg.get("max_jump_torso_ratio", 0.55)),
            dropout_hold_frames=int(filter_cfg.get("dropout_hold_frames", 3)),
        )
        self.assessor = HybridAssessor(
            models_dir=models_dir,
            cfg=self.cfg,
            use_jump_sequence_ml=use_jump_sequence_ml,
        )
        self._estimator: MediaPipePoseEstimator | None = None
        self._lock = threading.RLock()

    def _get_estimator(self) -> MediaPipePoseEstimator:
        if self._estimator is None:
            self._estimator = MediaPipePoseEstimator(
                model_path=self.pose_model_path,
                fallback_model_path=self.pose_fallback_path,
                num_poses=int(self.pose_cfg.get("num_poses", 3)),
                min_detection_confidence=float(self.pose_cfg.get("min_detection_confidence", 0.5)),
                min_presence_confidence=float(self.pose_cfg.get("min_presence_confidence", 0.5)),
                min_tracking_confidence=float(self.pose_cfg.get("min_tracking_confidence", 0.5)),
                running_mode="VIDEO",
            )
            logger.info("Initialized MediaPipePoseEstimator from %s", self.pose_model_path)
        return self._estimator

    def reset_stream_state(self) -> None:
        with self._lock:
            self.tracker.reset()
            self.smoother.reset()
            if self._estimator is not None:
                self._estimator.reset_tracking_gap()

    def close(self) -> None:
        with self._lock:
            if self._estimator is not None:
                self._estimator.close()
                self._estimator = None

    def __enter__(self) -> "ExerciseAssessmentPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
    ) -> tuple[PoseFrame | None, ReadinessStatus]:
        """Run Gate 0 on a single live or recorded frame (causal, thread-safe)."""
        with self._lock:
            candidates = self._get_estimator().detect(frame_bgr, timestamp_s)
            selected, _ = self.tracker.select(candidates)
            if selected is not None:
                selected = self.smoother.smooth(selected)
            readiness = check_readiness(
                selected,
                num_people_detected=len(candidates),
                min_visibility=self.min_visibility,
            )
            return selected, readiness

    def assess_pose_sequence(
        self,
        frames: list[PoseFrame],
        target_exercise: str,
    ) -> AssessmentResult:
        """Run Gate 0 readiness summary -> Gate 1 verification -> Gate 2 assessment."""
        if target_exercise not in SUPPORTED_EXERCISES:
            raise ValueError(
                f"Unsupported exercise '{target_exercise}'. Choose from {SUPPORTED_EXERCISES}."
            )

        min_dur = float(
            self.cfg.get("exercises", {}).get(target_exercise, {}).get("min_duration_s", 0.8)
        )
        disclaimer = str(
            self.cfg.get("project", {}).get(
                "disclaimer",
                "Objective movement-feature summary only. Not a medical diagnosis.",
            )
        )

        if len(frames) < 5:
            return AssessmentResult(
                status="not_ready",
                exercise=target_exercise,
                verified=False,
                is_correct=None,
                score=None,
                feedback=["Not enough frames with a visible full body. Step into view and try again."],
                disclaimer=disclaimer,
            )

        duration_s = max(0.0, frames[-1].timestamp_s - frames[0].timestamp_s)
        if duration_s < min_dur * 0.5:
            return AssessmentResult(
                status="not_ready",
                exercise=target_exercise,
                verified=False,
                is_correct=None,
                score=None,
                measurements={"clip_duration_s": round(duration_s, 3)},
                feedback=[f"Clip too short ({duration_s:.1f} s). Record at least {min_dur:.1f} s."],
                disclaimer=disclaimer,
            )

        ex_features = extract_features_for_exercise(
            target_exercise, frames, min_vis=0.30, cfg=self.cfg
        )
        ver_features = extract_verifier_features(frames, min_vis=0.25)

        scoring_basis = str(
            self.cfg.get("assessment", {}).get("scoring_basis", "engineering_thresholds_unvalidated")
        )

        verified, verify_msg = self.assessor.verify_exercise(
            target_exercise, ex_features, ver_features
        )
        if not verified:
            return AssessmentResult(
                status="wrong_exercise",
                exercise=target_exercise,
                verified=False,
                is_correct=None,
                score=None,
                measurements={k: round(float(v), 3) for k, v in ex_features.items() if v == v},
                feedback=[
                    f"Attempt could not be verified as '{target_exercise}'.",
                    verify_msg,
                ],
                disclaimer=disclaimer,
                scoring_basis=scoring_basis,
            )

        (
            is_correct,
            score,
            metrics,
            feedback,
            mode,
            ml_prob,
            hard_ok,
            failed_constraints,
            data_quality,
            reliability,
        ) = self.assessor.assess_correctness_detailed(
            target_exercise, ex_features, frames=frames
        )
        return AssessmentResult(
            status="assessed",
            exercise=target_exercise,
            verified=True,
            is_correct=is_correct,
            score=score,
            measurements=metrics,
            feedback=feedback,
            assessment_mode=mode,
            ml_probability_correct=ml_prob,
            disclaimer=disclaimer,
            hard_constraints_passed=hard_ok,
            failed_constraints=failed_constraints,
            data_quality_score=data_quality,
            reliability=reliability,
            scoring_basis=scoring_basis,
        )

    def assess_video(
        self,
        video_path: str | Path,
        target_exercise: str,
        save_annotated_path: str | Path | None = None,
        max_frames: int | None = None,
    ) -> AssessmentResult:
        """Process a recorded video end-to-end via unified ``FrameSource`` (thread-safe)."""
        with self._lock:
            self.reset_stream_state()
            collected: list[PoseFrame] = []
            writer: cv2.VideoWriter | None = None

            with FrameSource(video_path, max_frames=max_frames) as src:
                if save_annotated_path is not None:
                    out_path = Path(save_annotated_path)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, src.fps, (src.width, src.height))

                try:
                    for frame_bgr, ts, _ in src.frames():
                        pose, readiness = self.process_frame(frame_bgr, ts)
                        if pose is not None:
                            collected.append(pose)
                        if writer is not None:
                            vis_frame = draw_skeleton(frame_bgr, pose)
                            status_txt = "READY" if readiness.ready else "ADJUST FRAMING"
                            color = (60, 220, 80) if readiness.ready else (40, 180, 255)
                            cv2.putText(
                                vis_frame,
                                f"{target_exercise} | {status_txt}",
                                (16, 32),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.75,
                                color,
                                2,
                                cv2.LINE_AA,
                            )
                            writer.write(vis_frame)
                finally:
                    if writer is not None:
                        writer.release()

            return self.assess_pose_sequence(collected, target_exercise)
