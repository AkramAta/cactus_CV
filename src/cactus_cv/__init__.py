"""Cactus CV — Live-ready AI Exercise Assessment System.

Core package layout:
  - schema.py          : Canonical 13-joint skeleton & result dataclasses
  - filters.py         : Causal One-Euro filter for real-time smoothing
  - video_io.py        : Unified FrameSource (webcam or recorded video)
  - person_tracker.py  : Gate 0 child isolation, tracking & readiness checks
  - pose_estimator.py  : MediaPipe Pose Landmarker wrapper & skeleton renderer
  - features/          : Exercise-specific scale-invariant biomechanics
  - datasets.py        : K-DST, MMASD & own-data loaders (zip-streaming)
  - modeling/          : Strict child-wise splitting, CV training & plots
  - assessment/        : Hybrid biomechanical rules + ML scoring & feedback
  - pipeline.py        : End-to-end Gate 0 -> Gate 1 -> Gate 2 engine
  - api.py             : FastAPI backend for app integration
"""

__version__ = "1.0.0"
