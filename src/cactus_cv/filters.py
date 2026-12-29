"""Causal One-Euro filter with anti-jitter deadband, spike rejection & blip hold.

WHY THIS FILTER (instead of a moving average or Savitzky-Golay)?
  1. CAUSAL: Uses ONLY the current and previous frames — zero future lookahead,
     so the exact same filter runs on live webcam streams and recorded videos.
  2. SPEED-ADAPTIVE:
     - When the child stands still (Single Leg Stance), cutoff stays LOW ->
       kills annoying keypoint jitter.
     - When the child moves fast (Jump in Place takeoff), cutoff rises ->
       minimal lag so we don't flatten the jump peak!
  3. EXTRA ANTI-JITTER GUARDS (v0.2):
     - Micro-jitter deadband: ignores tiny sub-1.5px stationary shimmer.
     - Outlier spike clamping: dampens sudden single-frame landmark teleports.
     - Short-dropout hold: bridges 1–3 frame visibility blips cleanly before
       resetting so dropped (0, 0) joints never yank coordinates toward (0, 0).

Reference: Casiez, Roussel, Vogel (CHI 2012), "1€ Filter".
"""

from __future__ import annotations

import math

import numpy as np

from cactus_cv.schema import JOINT_INDEX, NUM_JOINTS, PoseFrame


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """Scalar causal One-Euro filter."""

    def __init__(
        self,
        min_cutoff: float = 0.80,
        beta: float = 0.015,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @property
    def last_value(self) -> float | None:
        return self._x_prev

    def __call__(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            self._dx_prev = 0.0
            return x

        dt = t - self._t_prev
        if dt <= 0.0:
            return self._x_prev

        # 1. Estimate smoothed velocity (dx/dt).
        a_d = _alpha(self.d_cutoff, dt)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # 2. Adapt cutoff frequency linearly with movement speed.
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # 3. Exponentially smooth the signal.
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


def _estimate_torso_px(frame: PoseFrame, min_vis: float) -> float | None:
    ls, rs = JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]
    lh, rh = JOINT_INDEX["left_hip"], JOINT_INDEX["right_hip"]
    if min(frame.visibility[ls], frame.visibility[rs], frame.visibility[lh], frame.visibility[rh]) < min_vis:
        return None
    s_mid = 0.5 * (frame.coords[ls] + frame.coords[rs])
    h_mid = 0.5 * (frame.coords[lh] + frame.coords[rh])
    dist = float(np.linalg.norm(s_mid - h_mid))
    return dist if dist > 5.0 else None


class PoseSmoother:
    """Applies a jitter-resistant causal One-Euro filter to each canonical joint."""

    def __init__(
        self,
        min_cutoff: float = 0.80,
        beta: float = 0.015,
        d_cutoff: float = 1.0,
        min_vis: float = 0.30,
        deadband_px: float = 1.5,
        max_jump_torso_ratio: float = 0.55,
        dropout_hold_frames: int = 3,
    ) -> None:
        self.min_vis = min_vis
        self.deadband_px = deadband_px
        self.max_jump_torso_ratio = max_jump_torso_ratio
        self.dropout_hold_frames = dropout_hold_frames

        self._xy_filters = [
            (
                OneEuroFilter(min_cutoff, beta, d_cutoff),
                OneEuroFilter(min_cutoff, beta, d_cutoff),
            )
            for _ in range(NUM_JOINTS)
        ]
        # Slightly heavier smoothing on z so live left/right turn cues stay calm.
        self._z_filters = [OneEuroFilter(min_cutoff=0.6, beta=0.01, d_cutoff=1.0) for _ in range(NUM_JOINTS)]
        self._last_xy: list[np.ndarray | None] = [None] * NUM_JOINTS
        self._dropout_counts: list[int] = [0] * NUM_JOINTS

    def reset(self) -> None:
        for fx, fy in self._xy_filters:
            fx.reset()
            fy.reset()
        for fz in self._z_filters:
            fz.reset()
        self._last_xy = [None] * NUM_JOINTS
        self._dropout_counts = [0] * NUM_JOINTS

    def smooth(self, frame: PoseFrame) -> PoseFrame:
        out = frame.copy()
        t = frame.timestamp_s
        torso_px = _estimate_torso_px(frame, self.min_vis)
        max_step = (torso_px * self.max_jump_torso_ratio) if torso_px is not None else None

        for j in range(NUM_JOINTS):
            fx, fy = self._xy_filters[j]
            fz = self._z_filters[j]
            vis = float(frame.visibility[j])

            if vis >= self.min_vis:
                self._dropout_counts[j] = 0
                raw_x = float(frame.coords[j, 0])
                raw_y = float(frame.coords[j, 1])

                # 1. Outlier spike damping (ignore improbable single-frame teleports
                #    when confidence is mediocre; always allow fast high-confidence jumps).
                prev = self._last_xy[j]
                if prev is not None and max_step is not None and vis < 0.75:
                    delta = np.array([raw_x - prev[0], raw_y - prev[1]], dtype=np.float32)
                    dist = float(np.linalg.norm(delta))
                    if dist > max_step and dist > 1e-3:
                        scale = max_step / dist
                        raw_x = float(prev[0] + delta[0] * scale)
                        raw_y = float(prev[1] + delta[1] * scale)

                sm_x = fx(raw_x, t)
                sm_y = fy(raw_y, t)

                # 2. Micro-jitter deadband for stationary shimmer.
                if prev is not None and self.deadband_px > 0.0:
                    if math.hypot(sm_x - float(prev[0]), sm_y - float(prev[1])) < self.deadband_px:
                        sm_x, sm_y = float(prev[0]), float(prev[1])

                out.coords[j, 0] = sm_x
                out.coords[j, 1] = sm_y
                self._last_xy[j] = np.array([sm_x, sm_y], dtype=np.float32)

                if frame.z_coords is not None and out.z_coords is not None:
                    out.z_coords[j] = fz(float(frame.z_coords[j]), t)
            else:
                self._dropout_counts[j] += 1
                prev = self._last_xy[j]
                if prev is not None and self._dropout_counts[j] <= self.dropout_hold_frames:
                    # Bridge brief 1–3 frame visibility blip without snapping to (0, 0).
                    # Add tiny epsilon so float32 storage still satisfies `>= min_vis` checks.
                    out.coords[j] = prev
                    out.visibility[j] = max(vis, min(1.0, self.min_vis + 1e-4))
                else:
                    # True dropout: reset so joint won't drag from a stale location later.
                    fx.reset()
                    fy.reset()
                    fz.reset()
                    self._last_xy[j] = None
        return out


def smooth_sequence(
    frames: list[PoseFrame],
    min_cutoff: float = 0.80,
    beta: float = 0.015,
    d_cutoff: float = 1.0,
    min_vis: float = 0.30,
) -> list[PoseFrame]:
    """Causally smooth an entire PoseFrame sequence frame-by-frame."""
    smoother = PoseSmoother(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff, min_vis=min_vis)
    return [smoother.smooth(f) for f in frames]
