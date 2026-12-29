"""Unified FrameSource abstraction for live webcams and recorded video files.

WHY THIS ABSTRACTION MATTERS:
  Our production app reads from a live camera stream, while debugging, testing,
  and child-wise evaluation read from saved video files. Wrapping both behind
  one iterator guarantees the exact same perception and assessment code runs
  in BOTH environments — zero "works on file, breaks on webcam" surprises.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import time

import cv2
import numpy as np


class FrameSource:
    """Context-managed video reader supporting webcam index (int) or file path."""

    def __init__(
        self,
        source: int | str | Path,
        fallback_fps: float = 30.0,
        max_frames: int | None = None,
    ) -> None:
        self.source = source
        self.is_live = isinstance(source, int)
        self.fallback_fps = fallback_fps
        self.max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None
        self.fps: float = fallback_fps
        self.width: int = 0
        self.height: int = 0
        self.frame_count: int | None = None

    def __enter__(self) -> "FrameSource":
        src = self.source if self.is_live else str(self.source)
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")

        reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = reported_fps if reported_fps > 1.0 else self.fallback_fps
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not self.is_live:
            self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(self) -> Iterator[tuple[np.ndarray, float, int]]:
        """Yield ``(frame_bgr, timestamp_s, frame_idx)`` tuples."""
        if self._cap is None:
            raise RuntimeError("FrameSource must be used inside a 'with' block.")

        start_wall = time.monotonic()
        frame_idx = 0
        while True:
            if self.max_frames is not None and frame_idx >= self.max_frames:
                break
            ok, frame = self._cap.read()
            if not ok:
                break
            if self.is_live:
                timestamp_s = time.monotonic() - start_wall
            else:
                timestamp_s = frame_idx / self.fps
            yield frame, timestamp_s, frame_idx
            frame_idx += 1
