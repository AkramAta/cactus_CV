"""Unit tests for pure GUI helper functions (no display or webcam needed)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.gui import (
    EXERCISE_CARDS,
    format_measurement_rows,
    summarize_result_banner,
)
from cactus_cv.schema import AssessmentResult, SUPPORTED_EXERCISES


def test_exercise_cards_cover_all_supported_exercises() -> None:
    assert set(EXERCISE_CARDS.keys()) == set(SUPPORTED_EXERCISES)
    for ex_id, meta in EXERCISE_CARDS.items():
        assert meta["title"]
        assert meta["camera_angle"]
        assert meta["instructions"]
        assert len(meta["metrics"]) >= 4, ex_id


def test_format_measurement_rows() -> None:
    stance_rows = dict(
        format_measurement_rows(
            "single_leg_stance",
            {
                "hold_duration_s": 5.203,
                "hip_sway_std_ratio": 0.022,
                "max_trunk_tilt_deg": 7.083,
                "ankle_visibility_rate": 0.966,
            },
        )
    )
    assert stance_rows["Hold Duration"] == "5.20 s"
    assert stance_rows["Max Trunk Tilt"] == "7.1°"
    assert stance_rows["Ankle Visibility"] == "97%"

    squat_rows = dict(
        format_measurement_rows(
            "squat",
            {"min_knee_angle_deg": 98.4, "completed_cycle": 1.0},
        )
    )
    assert squat_rows["Min Knee Angle"] == "98.4°"
    assert squat_rows["Full Cycle"] == "Yes"

    jump_rows = dict(
        format_measurement_rows(
            "jump_in_place",
            {"flight_time_s": 0.28, "takeoff_sync_diff_s": float("nan")},
        )
    )
    assert jump_rows["Flight Time"] == "0.28 s"
    assert jump_rows["Takeoff Sync Diff"] == "—"


def test_summarize_result_banner_statuses() -> None:
    ok_res = AssessmentResult("assessed", "squat", True, True, 88.5)
    badge, _, headline = summarize_result_banner(ok_res)
    assert badge == "CORRECT"
    assert "88.5" in headline

    bad_res = AssessmentResult("assessed", "squat", True, False, 42.0)
    assert summarize_result_banner(bad_res)[0] == "NEEDS WORK"

    unver = AssessmentResult("wrong_exercise", "squat", False, None, None)
    assert summarize_result_banner(unver)[0] == "NOT VERIFIED"

    not_ready = AssessmentResult("not_ready", "squat", False, None, None)
    assert summarize_result_banner(not_ready)[0] == "NOT READY"
