"""Smoke tests for MediaPipe PoseLandmarker, 3-Gate pipeline, and FastAPI backend."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.api import app
from cactus_cv.pipeline import ExerciseAssessmentPipeline
from cactus_cv.pose_estimator import MediaPipePoseEstimator


def _write_temp_video(path: Path, n_frames: int = 12, fps: float = 15.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for i in range(n_frames):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        cv2.circle(frame, (100 + i * 5, 120), 20, (50, 90, 180), -1)
        writer.write(frame)
    writer.release()


def test_mediapipe_pose_estimator_loads_and_runs(tmp_path: Path) -> None:
    """Verify MediaPipe PoseLandmarker loads and runs via the shared API pipeline.

    NOTE: MediaPipe LiteRT on Windows can throw 0xc0000008 when multiple
    PoseLandmarker graphs are repeatedly created/destroyed across threads in a
    single process. Reusing the single cached pipeline matches production.
    """
    from cactus_cv.api import _get_pipeline

    pipe = _get_pipeline()
    blank = np.full((240, 320, 3), 240, dtype=np.uint8)
    pose, readiness = pipe.process_frame(blank, timestamp_s=0.0)
    assert pose is None
    assert not readiness.ready

    vid = tmp_path / "empty_smoke.mp4"
    _write_temp_video(vid)
    res = pipe.assess_video(vid, target_exercise="squat")
    assert res.status == "not_ready"
    assert res.exercise == "squat"
    assert res.verified is False


def test_fastapi_endpoints(tmp_path: Path) -> None:
    from cactus_cv.api import _get_pipeline

    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["version"] == "1.0.0"

    pipe = _get_pipeline()
    r_ex = client.get("/exercises")
    assert r_ex.status_code == 200
    ex_list = r_ex.json()["exercises"]
    ids = [e["id"] for e in ex_list]
    assert ids == ["single_leg_stance", "squat", "jump_in_place"]
    # Parity check: /exercises MUST match HybridAssessor.get_active_mode()
    for entry in ex_list:
        assert entry["assessment_mode"] == pipe.assessor.get_active_mode(entry["id"])

    r_bad = client.post(
        "/assess/video",
        data={"exercise": "pushup"},
        files={"video": ("clip.mp4", b"fake", "video/mp4")},
    )
    assert r_bad.status_code == 400

    # Corrupted video returns HTTP 422 cleanly.
    r_corrupt = client.post(
        "/assess/video",
        data={"exercise": "squat"},
        files={"video": ("corrupt.mp4", b"not-a-valid-mp4-container", "video/mp4")},
    )
    assert r_corrupt.status_code == 422

    vid = tmp_path / "api_smoke.mp4"
    _write_temp_video(vid)
    with vid.open("rb") as f:
        r_ok = client.post(
            "/assess/video",
            data={"exercise": "single_leg_stance"},
            files={"video": ("api_smoke.mp4", f, "video/mp4")},
        )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["exercise"] == "single_leg_stance"
    assert "disclaimer" in body
    assert "scoring_basis" in body
