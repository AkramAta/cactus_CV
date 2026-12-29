"""FastAPI backend exposing Cactus CV V1.0 for mobile/web app integration.

Run locally with:
    .venv\\Scripts\\uvicorn.exe cactus_cv.api:app --app-dir src --reload
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import tempfile
import threading
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from cactus_cv import __version__
from cactus_cv.pipeline import ExerciseAssessmentPipeline
from cactus_cv.schema import SUPPORTED_EXERCISES

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB guard against oversized uploads

app = FastAPI(
    title="Cactus CV Exercise Assessment API",
    version=__version__,
    description=(
        "Objective movement-feature assessment API for Single Leg Stance, Squat, "
        "and Jump in Place (non-diagnostic screening/coaching support only)."
    ),
)

_pipeline: ExerciseAssessmentPipeline | None = None
_pipeline_lock = threading.Lock()


def _get_pipeline() -> ExerciseAssessmentPipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = ExerciseAssessmentPipeline()
    return _pipeline


def _sanitize_json(obj: Any) -> Any:
    """Replace NaN/Inf floats with None so JSON responses are strictly RFC-8259 compliant."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "cactus_cv", "version": __version__}


@app.get("/exercises")
def list_exercises() -> dict[str, Any]:
    pipe = _get_pipeline()
    exercises = []
    for name in SUPPORTED_EXERCISES:
        ex_cfg = pipe.cfg.get("exercises", {}).get(name, {})
        exercises.append({
            "id": name,
            "display_name": ex_cfg.get("display_name", name),
            "recommended_camera_angle": ex_cfg.get("camera_angle", "front"),
            "assessment_mode": pipe.assessor.get_active_mode(name),
        })
    return {"exercises": exercises}


@app.post("/assess/video")
async def assess_video_endpoint(
    exercise: str = Form(...),
    video: UploadFile = File(...),
) -> dict[str, Any]:
    if exercise not in SUPPORTED_EXERCISES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported exercise '{exercise}'. Choose from {SUPPORTED_EXERCISES}.",
        )

    payload = await video.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded video exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)

        with _pipeline_lock:
            result = _get_pipeline().assess_video(tmp_path, target_exercise=exercise)
        return _sanitize_json(result.to_dict())
    except RuntimeError as exc:
        logger.warning("Video assessment failed for exercise=%s: %s", exercise, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
