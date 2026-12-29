"""Exercise-specific biomechanical feature extractors."""

from typing import Any

from cactus_cv.features.jump_in_place import JUMP_FEATURE_NAMES, extract_jump_features
from cactus_cv.features.single_leg_stance import STANCE_FEATURE_NAMES, extract_stance_features
from cactus_cv.features.squat import SQUAT_FEATURE_NAMES, extract_squat_features
from cactus_cv.features.verifier import VERIFIER_FEATURE_NAMES, extract_verifier_features
from cactus_cv.schema import PoseFrame

FEATURE_NAMES_BY_EXERCISE: dict[str, tuple[str, ...]] = {
    "single_leg_stance": STANCE_FEATURE_NAMES,
    "squat": SQUAT_FEATURE_NAMES,
    "jump_in_place": JUMP_FEATURE_NAMES,
}


def extract_features_for_exercise(
    exercise: str,
    frames: list[PoseFrame],
    min_vis: float = 0.30,
    cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Dispatch to the right exercise-specific feature extractor using YAML thresholds."""
    th = (cfg or {}).get("exercises", {}).get(exercise, {}).get("thresholds", {})
    if exercise == "single_leg_stance":
        elev_th = float(th.get("ankle_elevation_ratio_min", 0.12))
        return extract_stance_features(frames, min_vis=min_vis, elevation_threshold_ratio=elev_th)
    if exercise == "squat":
        ret_knee = float(th.get("min_return_knee_angle_deg", 145.0))
        return extract_squat_features(frames, min_vis=min_vis, min_return_knee_angle_deg=ret_knee)
    if exercise == "jump_in_place":
        return extract_jump_features(frames, min_vis=min_vis)
    raise ValueError(f"Unsupported exercise: {exercise}")


__all__ = [
    "FEATURE_NAMES_BY_EXERCISE",
    "STANCE_FEATURE_NAMES",
    "SQUAT_FEATURE_NAMES",
    "JUMP_FEATURE_NAMES",
    "VERIFIER_FEATURE_NAMES",
    "extract_stance_features",
    "extract_squat_features",
    "extract_jump_features",
    "extract_verifier_features",
    "extract_features_for_exercise",
]
