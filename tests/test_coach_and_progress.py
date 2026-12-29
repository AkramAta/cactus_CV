"""Unit tests for interactive coach, anti-jitter smoothing, demo generator & progress tracker."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.assessment.ml_assessor import HybridAssessor
from cactus_cv.coach import (
    AutoStartStateMachine,
    CueDebouncer,
    evaluate_live_form_cue,
    evaluate_live_positioning,
)
from cactus_cv.demo_generator import ensure_demo_videos
from cactus_cv.features.geometry import longest_true_run_seconds
from cactus_cv.filters import PoseSmoother
from cactus_cv.modeling.sequence_models import extract_jump_sequence_tensor
from cactus_cv.progress import ProgressTracker
from cactus_cv.schema import AssessmentResult, JOINT_INDEX, NUM_JOINTS, PoseFrame, ReadinessStatus


def _make_pose(
    t: float = 0.0,
    z_left_sh: float = 0.0,
    z_right_sh: float = 0.0,
    dx: float = 0.0,
    scale: float = 1.0,
    image_size: tuple[int, int] = (1000, 700),
) -> PoseFrame:
    coords = np.array([
        [500, 150], [450, 210], [550, 210],
        [435, 290], [565, 290], [430, 350], [570, 350],
        [465, 360], [535, 360], [465, 480], [535, 480],
        [465, 595], [535, 595],
    ], dtype=np.float32) * scale
    coords[:, 0] += dx
    z = np.zeros((NUM_JOINTS,), dtype=np.float32)
    z[JOINT_INDEX["left_shoulder"]] = z_left_sh
    z[JOINT_INDEX["right_shoulder"]] = z_right_sh
    vis = np.ones((NUM_JOINTS,), dtype=np.float32) * 0.95
    return PoseFrame(coords=coords, visibility=vis, timestamp_s=t, image_size=image_size, z_coords=z)


def test_coach_turn_and_centering_instructions() -> None:
    ready = ReadinessStatus(ready=True, other_person_present=False, num_people_detected=1)

    # Front view facing camera squarely -> ready
    p_ok = _make_pose(z_left_sh=0.0, z_right_sh=0.0)
    fb_ok = evaluate_live_positioning(p_ok, ready, "single_leg_stance")
    assert fb_ok.ready_to_start

    # Rotated right shoulder back -> turn slightly left
    p_turn_l = _make_pose(z_left_sh=-0.25, z_right_sh=0.05)
    fb_l = evaluate_live_positioning(p_turn_l, ready, "single_leg_stance")
    assert not fb_l.orientation_ok
    assert fb_l.turn_instruction is not None and "left" in fb_l.turn_instruction.lower()

    # Rotated left shoulder back -> turn slightly right
    p_turn_r = _make_pose(z_left_sh=0.25, z_right_sh=-0.05)
    fb_r = evaluate_live_positioning(p_turn_r, ready, "single_leg_stance")
    assert not fb_r.orientation_ok
    assert fb_r.turn_instruction is not None and "right" in fb_r.turn_instruction.lower()

    # Squat facing dead-on front -> prompt ~45 deg turn
    fb_sq = evaluate_live_positioning(p_ok, ready, "squat")
    assert not fb_sq.orientation_ok
    assert "45" in (fb_sq.turn_instruction or "")

    # Off-center left -> step right
    p_off = _make_pose(dx=-350.0)
    fb_off = evaluate_live_positioning(p_off, ready, "single_leg_stance")
    assert not fb_off.framing_ok
    assert "right" in fb_off.primary_cue.lower()

    # Live form cue works during recording
    cue = evaluate_live_form_cue(p_ok, "single_leg_stance", elapsed_s=1.0, attempt_frames=[p_ok])
    assert isinstance(cue, str) and len(cue) > 5


def test_auto_start_state_machine_and_debouncer() -> None:
    sm = AutoStartStateMachine(ready_hold_s=1.0, countdown_s=3.0, record_window_s=2.0)
    assert sm.state == "ALIGNING"
    assert sm.update(True, 0.0) == "entered_ready_lock"
    assert sm.update(False, 0.4) == "lost_ready_lock"
    assert sm.state == "ALIGNING"

    sm.update(True, 1.0)
    assert sm.update(True, 2.1) == "countdown_started"
    assert sm.state == "COUNTDOWN"
    assert sm.update(True, 5.2) == "recording_started"
    assert sm.state == "RECORDING"
    assert sm.update(True, 7.3) == "recording_completed"
    assert sm.state == "COMPLETED"

    deb = CueDebouncer(min_hold_s=0.5)
    assert deb.update("First", 0.0) == "First"
    assert deb.update("Second", 0.2) == "First"
    assert deb.update("Second", 0.6) == "Second"


def test_anti_jitter_deadband_and_short_dropout_hold() -> None:
    sm = PoseSmoother(deadband_px=2.0, dropout_hold_frames=2, min_vis=0.35)
    base = _make_pose(0.0)
    s0 = sm.smooth(base)

    # Tiny 0.5px shimmer should be suppressed by deadband
    shimmer = _make_pose(1 / 30.0, dx=0.5)
    s1 = sm.smooth(shimmer)
    assert np.allclose(s1.coords, s0.coords)

    # 1-frame visibility blip should hold last valid coordinate AND keep vis >= min_vis.
    blip = _make_pose(2 / 30.0)
    blip.coords[JOINT_INDEX["left_ankle"]] = (0.0, 0.0)
    blip.visibility[JOINT_INDEX["left_ankle"]] = 0.0
    s2 = sm.smooth(blip)
    assert s2.point("left_ankle")[1] > 400.0
    assert s2.vis("left_ankle") >= 0.35


def test_progress_tracker_and_csv_export(tmp_path: Path) -> None:
    db = tmp_path / "prog.db"
    tracker = ProgressTracker(db)
    for idx, (score, hold, ok) in enumerate([(55.0, 1.5, False), (68.0, 2.5, True), (82.0, 3.6, True), (91.0, 4.8, True)]):
        res = AssessmentResult(
            status="assessed",
            exercise="single_leg_stance",
            verified=True,
            is_correct=ok,
            score=score,
            measurements={"hold_duration_s": hold},
        )
        tracker.log_attempt("C_TEST", res, timestamp_utc=f"2026-12-22T10:0{idx}:00+00:00")

    summary = tracker.get_progress_summary("C_TEST", "single_leg_stance")
    assert summary["total_attempts"] == 4
    assert summary["pass_rate_pct"] == 75.0
    assert summary["best_score"] == 91.0
    assert "Improving" in summary["trend_label"]

    csv_path = tracker.export_csv(tmp_path / "out.csv", child_id="C_TEST")
    assert csv_path.exists()
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 5


def test_demo_generator_creates_readable_mp4s(tmp_path: Path) -> None:
    paths = ensure_demo_videos(tmp_path, overwrite=True)
    assert set(paths.keys()) == {"single_leg_stance", "squat", "jump_in_place"}
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 10_000
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert n >= 100


def test_hybrid_assessor_defaults_and_no_duration_shortcut() -> None:
    assessor = HybridAssessor()
    assert "single_leg_stance" in assessor.correctness_bundles
    assert "clip_duration_s" not in assessor.correctness_bundles["single_leg_stance"]["feature_names"]

    # Jump pre-experiment tabular RF is disabled by default -> rules-only.
    assert "jump_in_place" not in assessor.correctness_bundles
    _, _, _, jump_fb, jump_mode, jump_prob = assessor.assess_correctness(
        "jump_in_place",
        {"norm_jump_height_ankles": 0.35, "norm_jump_height_hips": 0.30, "flight_duration_s": 0.25},
    )
    assert jump_mode == "biomechanical_rules"
    assert jump_prob is None
    assert any("disabled by default" in msg.lower() for msg in jump_fb)

    # Squat defaults to rules-only until own_squat_binary.joblib is trained.
    if not (assessor.models_dir / "own_squat_binary.joblib").exists():
        assert "squat" not in assessor.correctness_bundles
        _, _, _, sq_fb, sq_mode, sq_prob = assessor.assess_correctness(
            "squat",
            {"min_knee_angle_deg": 95.0, "hip_drop_ratio": 0.45, "completed_cycle": 1.0},
        )
        assert sq_mode == "biomechanical_rules"
        assert sq_prob is None
        assert any("train_own_squat.py" in msg for msg in sq_fb)


def test_jump_sequence_model_duration_invariant_and_inference() -> None:
    # Build a synthetic 20-frame jump and a 2x time-stretched version (same poses, 2x duration).
    base_frames = [_make_pose(t=i / 30.0, dx=2.0 * np.sin(np.pi * i / 19.0)) for i in range(20)]
    for i, f in enumerate(base_frames):
        lift = 40.0 * np.sin(np.pi * i / 19.0)
        f.coords[JOINT_INDEX["left_ankle"], 1] -= lift
        f.coords[JOINT_INDEX["right_ankle"], 1] -= lift
    stretched_frames = [_make_pose(t=2.0 * f.timestamp_s) for f in base_frames]
    for dst, src in zip(stretched_frames, base_frames):
        dst.coords = src.coords.copy()
        dst.visibility = src.visibility.copy()

    seq_a = extract_jump_sequence_tensor(base_frames)
    seq_b = extract_jump_sequence_tensor(stretched_frames)
    assert seq_a.shape == (64, 71)
    assert seq_a.dtype == np.float32
    assert np.isfinite(seq_a).all()
    # Mathematically invariant to clip_duration_s!
    assert np.allclose(seq_a, seq_b, atol=1e-6)

    assessor = HybridAssessor()
    assert assessor.use_jump_sequence_ml is False
    assert assessor.get_active_mode("jump_in_place") == "biomechanical_rules"

    # Default V1.0 Jump returns rules-only even when pose frames are passed.
    _, _, _, def_fb, def_mode, def_prob = assessor.assess_correctness(
        "jump_in_place",
        {"norm_jump_height_ankles": 0.35, "norm_jump_height_hips": 0.30, "flight_time_s": 0.25},
        frames=base_frames,
    )
    assert def_mode == "biomechanical_rules"
    assert def_prob is None
    assert any("disabled by default" in msg.lower() for msg in def_fb)

    # Opt-in experimental MS-TCN-BiGRU still loads and runs cleanly.
    if (assessor.models_dir / "kdst_jump_mstcn_bigru.pt").exists():
        opt_in = HybridAssessor(use_jump_sequence_ml=True)
        assert opt_in.jump_seq_predictor is not None
        assert opt_in.get_active_mode("jump_in_place") == "hybrid_sequence_ml_and_rules"
        _, _, _, fb, mode, prob = opt_in.assess_correctness(
            "jump_in_place",
            {"norm_jump_height_ankles": 0.35, "norm_jump_height_hips": 0.30, "flight_time_s": 0.25},
            frames=base_frames,
        )
        assert mode == "hybrid_sequence_ml_and_rules"
        assert prob is not None and 0.0 <= prob <= 1.0
        assert any("ms-tcn-bigru" in msg.lower() for msg in fb)


def test_hard_constraint_blocks_short_stance_hold_from_passing() -> None:
    assessor = HybridAssessor()
    # Reproduces the v0.2 live bug: 2.17 s hold (target: 3.0 s) with strong balance stats.
    features = {
        "hold_duration_s": 2.17,
        "max_ankle_elevation_ratio": 0.55,
        "mean_ankle_elevation_ratio": 0.30,
        "p90_ankle_elevation_ratio": 0.45,
        "fraction_elevated": 0.60,
        "hip_sway_std_ratio": 0.03,
        "shoulder_sway_std_ratio": 0.05,
        "max_trunk_tilt_deg": 5.0,
        "mean_trunk_tilt_deg": 3.0,
        "standing_knee_angle_mean_deg": 172.0,
        "raised_knee_angle_min_deg": 120.0,
        "ankle_visibility_rate": 0.95,
    }
    ok, score, _, fb, _, _, hard_ok, failed, dq, rel = assessor.assess_correctness_detailed(
        "single_leg_stance", features
    )
    assert hard_ok is False
    assert ok is False
    assert score <= 59.0
    assert any("2.17" in msg for msg in failed)
    assert dq is not None and dq >= 80.0 and rel == "high"
    assert any("cannot override" in msg.lower() for msg in fb)


def test_longest_true_run_bridges_single_frame_glitch() -> None:
    ts = [i * 0.1 for i in range(40)]  # 0.0s .. 3.9s
    mask = [True] * 35 + [False] * 5
    mask[15] = False  # 1-frame transient glitch in middle of a 3.4s hold
    dur = longest_true_run_seconds(mask, ts, max_gap_frames=2)
    assert abs(dur - 3.4) < 1e-6


def test_train_own_squat_video_extractor_api_parity(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import train_own_squat

    vid = tmp_path / "synth_squat.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for _ in range(10):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    class _FakeEstimator:
        def reset_tracking_gap(self) -> None:
            pass

        def detect(self, frame_bgr: np.ndarray, ts: float) -> list[PoseFrame]:
            return [_make_pose(t=ts, image_size=(320, 240))]

    feats = train_own_squat._extract_video_squat_features(vid, _FakeEstimator())
    assert "min_knee_angle_deg" in feats
    assert "completed_cycle" in feats
