"""CLI: Assess a recorded exercise video end-to-end (Gate 0 -> Gate 1 -> Gate 2).

Usage:
    .venv\\Scripts\\python.exe scripts/run_video.py --video clip.mp4 --exercise squat
    .venv\\Scripts\\python.exe scripts/run_video.py --video clip.mp4 --exercise single_leg_stance --save-annotated out.mp4 --output report.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.pipeline import ExerciseAssessmentPipeline
from cactus_cv.schema import SUPPORTED_EXERCISES


def _clean(obj):
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess an exercise video with Cactus CV.")
    parser.add_argument("--video", required=True, help="Path to input video file (.mp4, .avi, etc.)")
    parser.add_argument("--exercise", required=True, choices=SUPPORTED_EXERCISES)
    parser.add_argument("--save-annotated", default=None, help="Optional output path for annotated skeleton video")
    parser.add_argument("--output", default=None, help="Optional output path for JSON report")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick tests")
    args = parser.parse_args()

    with ExerciseAssessmentPipeline() as pipeline:
        result = pipeline.assess_video(
            args.video,
            target_exercise=args.exercise,
            save_annotated_path=args.save_annotated,
            max_frames=args.max_frames,
        )

    payload = _clean(result.to_dict())
    text = json.dumps(payload, indent=2)
    print(text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"\nReport saved to {out_path}")


if __name__ == "__main__":
    main()
