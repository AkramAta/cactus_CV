"""CLI: Live webcam exercise assessment with real-time skeleton overlay.

Controls:
  SPACE : Start / stop recording an exercise attempt and score it immediately
  R     : Reset tracker & clear current score
  Q     : Quit

Usage:
    .venv\\Scripts\\python.exe scripts/run_live.py --exercise single_leg_stance --camera 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.pipeline import ExerciseAssessmentPipeline
from cactus_cv.pose_estimator import draw_skeleton
from cactus_cv.schema import PoseFrame, SUPPORTED_EXERCISES
from cactus_cv.video_io import FrameSource


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live webcam exercise assessment.")
    parser.add_argument("--exercise", default="single_leg_stance", choices=SUPPORTED_EXERCISES)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    args = parser.parse_args()

    recording = False
    attempt_frames: list[PoseFrame] = []
    last_banner = "Press SPACE to start attempt | Q to quit"
    last_color = (255, 220, 80)

    with ExerciseAssessmentPipeline() as pipeline, FrameSource(args.camera) as src:
        for frame_bgr, ts, _ in src.frames():
            pose, readiness = pipeline.process_frame(frame_bgr, ts)
            canvas = draw_skeleton(frame_bgr, pose)

            if recording and pose is not None:
                attempt_frames.append(pose)

            status_txt = "RECORDING" if recording else ("READY" if readiness.ready else "ADJUST FRAMING")
            status_color = (50, 80, 255) if recording else ((60, 220, 80) if readiness.ready else (40, 180, 255))

            cv2.putText(canvas, f"{args.exercise} | {status_txt}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2, cv2.LINE_AA)
            cv2.putText(canvas, last_banner, (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.60, last_color, 2, cv2.LINE_AA)
            if readiness.cues:
                cv2.putText(canvas, readiness.cues[0], (16, canvas.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2, cv2.LINE_AA)

            cv2.imshow("Cactus CV — Live Assessment", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                recording = False
                attempt_frames.clear()
                pipeline.reset_stream_state()
                last_banner = "Reset. Press SPACE to start attempt | Q to quit"
                last_color = (255, 220, 80)
            if key == ord(" "):
                if not recording:
                    attempt_frames.clear()
                    recording = True
                    last_banner = "Recording... Press SPACE again to score!"
                    last_color = (50, 80, 255)
                else:
                    recording = False
                    res = pipeline.assess_pose_sequence(attempt_frames, args.exercise)
                    if res.status == "assessed":
                        verdict = "CORRECT" if res.is_correct else "NEEDS WORK"
                        last_banner = f"{verdict} | Score: {res.score:.1f}/100 ({res.assessment_mode})"
                        last_color = (60, 220, 80) if res.is_correct else (40, 140, 255)
                    else:
                        last_banner = f"{res.status.upper()}: {res.feedback[0] if res.feedback else ''}"
                        last_color = (40, 180, 255)
                    print(res.to_dict())

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
