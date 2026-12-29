"""Generate clean animated instructional demo videos for each exercise.

If you later record a real therapist/child video and place it at
``assets/demos/<exercise>_demo.mp4``, ``ensure_demo_videos()`` keeps it intact
and the GUI automatically plays your real video instead!
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from cactus_cv.schema import SUPPORTED_EXERCISES

DEFAULT_DEMO_DIR = Path("assets/demos")
DEMO_WIDTH, DEMO_HEIGHT = 640, 420
DEMO_FPS = 30


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _draw_bg(canvas: np.ndarray, title: str, angle_label: str, caption: str, floor_y: int = 345) -> None:
    canvas[:] = (26, 20, 15)  # deep dark-slate BGR
    # Subtle floor line
    cv2.line(canvas, (70, floor_y), (DEMO_WIDTH - 70, floor_y), (90, 110, 130), 2, cv2.LINE_AA)
    # Header bar
    cv2.rectangle(canvas, (0, 0), (DEMO_WIDTH, 52), (46, 36, 28), -1)
    cv2.putText(canvas, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, angle_label, (DEMO_WIDTH - 190, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 189, 56), 1, cv2.LINE_AA)
    # Bottom caption strip
    cv2.rectangle(canvas, (0, DEMO_HEIGHT - 54), (DEMO_WIDTH, DEMO_HEIGHT), (38, 30, 22), -1)
    cv2.putText(canvas, caption, (24, DEMO_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 255, 230), 2, cv2.LINE_AA)


def _draw_person(canvas: np.ndarray, pts: dict[str, tuple[int, int]], highlight_color=(80, 225, 130)) -> None:
    bones = [
        ("ls", "rs"), ("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw"),
        ("ls", "lh"), ("rs", "rh"), ("lh", "rh"),
        ("lh", "lk"), ("lk", "la"), ("rh", "rk"), ("rk", "ra"),
    ]
    for a, b in bones:
        cv2.line(canvas, pts[a], pts[b], (248, 200, 70), 6, cv2.LINE_AA)
    # Head
    hx, hy = pts["head"]
    cv2.circle(canvas, (hx, hy), 22, (245, 235, 220), -1, cv2.LINE_AA)
    cv2.circle(canvas, (hx, hy), 22, (248, 200, 70), 3, cv2.LINE_AA)
    # Joints
    for k, pt in pts.items():
        if k != "head":
            cv2.circle(canvas, pt, 7, highlight_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 7, (20, 20, 20), 1, cv2.LINE_AA)


def _render_stance_demo(out_path: Path) -> None:
    n_frames = 6 * DEMO_FPS  # 6 seconds
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), DEMO_FPS, (DEMO_WIDTH, DEMO_HEIGHT))
    cx, floor_y = DEMO_WIDTH // 2, 345

    for i in range(n_frames):
        t = i / DEMO_FPS
        if t < 1.0:
            lift = 0.0
            caption = "Step 1: Stand tall facing the camera"
            hold_t = 0.0
        elif t < 1.7:
            lift = (t - 1.0) / 0.7
            caption = "Step 2: Slowly lift one foot off the floor"
            hold_t = 0.0
        elif t < 4.9:
            lift = 1.0
            hold_t = t - 1.7
            caption = f"Step 3: Hold steady! ({min(hold_t, 3.0):.1f}s / 3.0s)"
        else:
            lift = max(0.0, 1.0 - (t - 4.9) / 0.7)
            caption = "Step 4: Lower foot softly back down"
            hold_t = 0.0

        canvas = np.zeros((DEMO_HEIGHT, DEMO_WIDTH, 3), dtype=np.uint8)
        _draw_bg(canvas, "Single Leg Stance (Demo)", "Front View (0 deg)", caption, floor_y)

        # Tiny natural breathing sway
        sway = int(3 * math.sin(t * 2.5) * lift)
        pts = {
            "head": (cx + sway, 108),
            "ls": (cx - 38 + sway, 152),
            "rs": (cx + 38 + sway, 152),
            "le": (cx - 58 - int(18 * lift), 192 - int(22 * lift)),
            "lw": (cx - 72 - int(32 * lift), 232 - int(58 * lift)),
            "re": (cx + 58 + int(18 * lift), 192 - int(22 * lift)),
            "rw": (cx + 72 + int(32 * lift), 232 - int(58 * lift)),
            "lh": (cx - 22 + sway, 224),
            "rh": (cx + 22 + sway, 224),
            "lk": (cx - 22, 286),
            "la": (cx - 22, floor_y),
            "rk": (int(_lerp(cx + 22, cx + 62, lift)), int(_lerp(286, 260, lift))),
            "ra": (int(_lerp(cx + 22, cx - 2, lift)), int(_lerp(floor_y, 278, lift))),
        }
        _draw_person(canvas, pts)

        if hold_t > 0:
            pct = min(1.0, hold_t / 3.0)
            center = (DEMO_WIDTH - 105, 165)
            cv2.circle(canvas, center, 44, (65, 65, 65), 6, cv2.LINE_AA)
            cv2.ellipse(canvas, center, (44, 44), -90, 0, int(360 * pct), (80, 225, 130), 7, cv2.LINE_AA)
            cv2.putText(canvas, f"{min(hold_t, 3.0):.1f}s", (center[0] - 26, center[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 255, 240), 2, cv2.LINE_AA)

        writer.write(canvas)
    writer.release()


def _render_squat_demo(out_path: Path) -> None:
    n_frames = 6 * DEMO_FPS
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), DEMO_FPS, (DEMO_WIDTH, DEMO_HEIGHT))
    cx, floor_y = DEMO_WIDTH // 2, 345

    for i in range(n_frames):
        t = i / DEMO_FPS
        if t < 1.0:
            depth = 0.0
            caption = "Step 1: Stand at a ~45 deg angle to the camera"
        elif t < 2.6:
            depth = (t - 1.0) / 1.6
            caption = "Step 2: Push hips back and bend both knees"
        elif t < 3.4:
            depth = 1.0
            caption = "Step 3: Reach ~95-110 deg knee angle, chest up"
        elif t < 5.0:
            depth = 1.0 - (t - 3.4) / 1.6
            caption = "Step 4: Stand smoothly back up"
        else:
            depth = 0.0
            caption = "Great full squat cycle!"

        canvas = np.zeros((DEMO_HEIGHT, DEMO_WIDTH, 3), dtype=np.uint8)
        _draw_bg(canvas, "Squat (Demo)", "~45 deg Oblique", caption, floor_y)

        # Smooth ease
        e = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, depth)))
        hip_dx = int(-52 * e)
        hip_dy = int(68 * e)
        sh_dx = int(-16 * e)
        sh_dy = int(60 * e)
        knee_dx = int(18 * e)
        knee_dy = int(10 * e)

        pts = {
            "head": (cx + sh_dx, 108 + sh_dy),
            "ls": (cx - 14 + sh_dx, 152 + sh_dy),
            "rs": (cx + 16 + sh_dx, 152 + sh_dy),
            "le": (cx - 8 + int(40 * e), 192 + int(22 * e)),
            "lw": (cx + int(76 * e), 228 - int(18 * e)),
            "re": (cx + 22 + int(40 * e), 192 + int(22 * e)),
            "rw": (cx + 26 + int(76 * e), 228 - int(18 * e)),
            "lh": (cx - 10 + hip_dx, 224 + hip_dy),
            "rh": (cx + 14 + hip_dx, 224 + hip_dy),
            "lk": (cx - 8 + knee_dx, 286 + knee_dy),
            "la": (cx - 8, floor_y),
            "rk": (cx + 16 + knee_dx, 286 + knee_dy),
            "ra": (cx + 16, floor_y),
        }
        _draw_person(canvas, pts)

        angle_deg = int(_lerp(175, 96, e))
        kx, ky = pts["rk"]
        cv2.putText(canvas, f"Knee: {angle_deg} deg", (kx + 24, ky - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 235, 160) if angle_deg <= 115 else (235, 235, 235), 2, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()


def _render_jump_demo(out_path: Path) -> None:
    n_frames = 5 * DEMO_FPS
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), DEMO_FPS, (DEMO_WIDTH, DEMO_HEIGHT))
    cx, floor_y = DEMO_WIDTH // 2, 345

    for i in range(n_frames):
        t = i / DEMO_FPS
        y_off = 0
        crouch = 0.0
        arm_up = 0.0
        if t < 1.1:
            caption = "Step 1: Pause still on the floor for 1 second"
        elif t < 1.7:
            crouch = math.sin(math.pi * (t - 1.1) / 0.6)
            caption = "Step 2: Quick knee bend to load power"
        elif t < 2.6:
            p = (t - 1.7) / 0.9
            y_off = -int(92 * math.sin(math.pi * p))
            arm_up = math.sin(math.pi * p)
            caption = "Step 3: Jump UP with both feet together!"
        elif t < 3.2:
            crouch = 0.6 * math.sin(math.pi * (t - 2.6) / 0.6)
            caption = "Step 4: Land softly in the SAME spot"
        else:
            caption = "Great jump in place!"

        canvas = np.zeros((DEMO_HEIGHT, DEMO_WIDTH, 3), dtype=np.uint8)
        _draw_bg(canvas, "Jump in Place (Demo)", "Front View (0 deg)", caption, floor_y)

        # Highlight target landing pad
        cv2.line(canvas, (cx - 55, floor_y), (cx + 55, floor_y), (80, 225, 130), 4, cv2.LINE_AA)
        hip_drop = int(28 * crouch)
        knee_out = int(12 * crouch)

        pts = {
            "head": (cx, 128 + y_off + hip_drop),
            "ls": (cx - 38, 170 + y_off + hip_drop),
            "rs": (cx + 38, 170 + y_off + hip_drop),
            "le": (cx - 58, int(_lerp(212, 132, arm_up)) + y_off + hip_drop),
            "lw": (cx - 72, int(_lerp(248, 92, arm_up)) + y_off + hip_drop),
            "re": (cx + 58, int(_lerp(212, 132, arm_up)) + y_off + hip_drop),
            "rw": (cx + 72, int(_lerp(248, 92, arm_up)) + y_off + hip_drop),
            "lh": (cx - 22, 236 + y_off + hip_drop),
            "rh": (cx + 22, 236 + y_off + hip_drop),
            "lk": (cx - 22 - knee_out, 290 + y_off + int(hip_drop * 0.5)),
            "la": (cx - 22, floor_y + y_off),
            "rk": (cx + 22 + knee_out, 290 + y_off + int(hip_drop * 0.5)),
            "ra": (cx + 22, floor_y + y_off),
        }
        _draw_person(canvas, pts)
        if y_off < -15:
            cv2.putText(canvas, "AIRBORNE!", (cx + 85, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (80, 225, 130), 2, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()


def ensure_demo_videos(demo_dir: str | Path = DEFAULT_DEMO_DIR, overwrite: bool = False) -> dict[str, Path]:
    """Generate missing exercise demo MP4s; preserve any user-supplied real recordings."""
    out_dir = Path(demo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "single_leg_stance": _render_stance_demo,
        "squat": _render_squat_demo,
        "jump_in_place": _render_jump_demo,
    }
    paths: dict[str, Path] = {}
    for ex in SUPPORTED_EXERCISES:
        p = out_dir / f"{ex}_demo.mp4"
        if overwrite or not p.exists():
            builders[ex](p)
        paths[ex] = p
    return paths
