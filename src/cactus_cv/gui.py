"""Interactive desktop GUI for Cactus CV Exercise Assessment (v0.2).

Features:
  1. Exercise Selector with Child Profile ID, Watch-Demo & Auto-Start toggles
  2. Pre-Exercise Demo Video Player (plays real or generated demo MP4 in a loop)
  3. Live Interactive Coach (immediate framing + left/right turn + form cues)
  4. Hands-Free Readiness Lock -> 3..2..1..GO! Countdown -> Timed Window -> Auto-Score
  5. Progress & Statistics Dashboard (SQLite history, Matplotlib charts, CSV export)

Run with:
    .venv\\Scripts\\python.exe scripts/run_app.py
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

from cactus_cv.coach import (
    AutoStartStateMachine,
    CueDebouncer,
    evaluate_live_form_cue,
    evaluate_live_positioning,
)
from cactus_cv.demo_generator import ensure_demo_videos
from cactus_cv.pipeline import ExerciseAssessmentPipeline
from cactus_cv.pose_estimator import draw_skeleton
from cactus_cv.progress import ProgressTracker
from cactus_cv.schema import AssessmentResult, PoseFrame, SUPPORTED_EXERCISES

try:
    import winsound
except ImportError:  # Non-Windows fallback
    winsound = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Color Palette (modern dark-slate theme)
# ---------------------------------------------------------------------------
BG = "#0f172a"
SURFACE = "#1e293b"
SURFACE_ALT = "#263449"
BORDER = "#334155"
ACCENT = "#38bdf8"
ACCENT_DARK = "#0284c7"
TEXT = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
GREEN = "#22c55e"
AMBER = "#f59e0b"
RED = "#ef4444"

FONT_FAMILY = "Segoe UI"

# ---------------------------------------------------------------------------
# Exercise metadata & pure display helpers (unit-testable without a display)
# ---------------------------------------------------------------------------
EXERCISE_CARDS: dict[str, dict[str, Any]] = {
    "single_leg_stance": {
        "title": "Single Leg Stance",
        "subtitle": "Tree Pose · Static Balance",
        "camera_angle": "Front View (0°)",
        "instructions": (
            "Face the camera with full body visible.\n"
            "Lift one foot clearly off the floor and hold steady\n"
            "for at least 3 seconds."
        ),
        "metrics": [
            ("hold_duration_s", "Hold Duration", " s", 2),
            ("hip_sway_std_ratio", "Hip Sway", " torso w", 3),
            ("max_trunk_tilt_deg", "Max Trunk Tilt", "°", 1),
            ("standing_knee_angle_mean_deg", "Standing Knee", "°", 1),
            ("max_ankle_elevation_ratio", "Ankle Lift Ratio", "", 2),
            ("ankle_visibility_rate", "Ankle Visibility", "%", 0),
        ],
    },
    "squat": {
        "title": "Squat",
        "subtitle": "Quasi-Static Joint Flexion",
        "camera_angle": "~45° Oblique View",
        "instructions": (
            "Stand at a ~45° semi-side angle with shoulders to\n"
            "ankles visible. Bend down smoothly, then return\n"
            "all the way back to standing."
        ),
        "metrics": [
            ("min_knee_angle_deg", "Min Knee Angle", "°", 1),
            ("knee_rom_deg", "Knee Range", "°", 1),
            ("max_trunk_lean_deg", "Max Trunk Lean", "°", 1),
            ("knee_symmetry_diff_deg", "Knee Symmetry Diff", "°", 1),
            ("hip_drop_ratio", "Hip Drop Ratio", "", 2),
            ("completed_cycle", "Full Cycle", "", 0),
        ],
    },
    "jump_in_place": {
        "title": "Jump in Place",
        "subtitle": "Dynamic Ballistic Task",
        "camera_angle": "Front View (0°–30°)",
        "instructions": (
            "Leave extra headroom above your head and pause\n"
            "1 second before jumping so the floor baseline locks.\n"
            "Jump with both feet together and land in place."
        ),
        "metrics": [
            ("flight_time_s", "Flight Time", " s", 2),
            ("norm_jump_height_ankles", "Ankle Rise Ratio", "", 2),
            ("norm_jump_height_hips", "Hip Rise Ratio", "", 2),
            ("takeoff_sync_diff_s", "Takeoff Sync Diff", " s", 2),
            ("horizontal_drift_ratio", "Horizontal Drift", " torso w", 2),
            ("landing_sway_ratio", "Landing Sway", " torso w", 2),
        ],
    },
}


def format_measurement_rows(
    exercise: str,
    measurements: dict[str, float],
) -> list[tuple[str, str]]:
    """Format raw feature measurements into friendly ``(label, formatted_value)`` pairs."""
    card = EXERCISE_CARDS.get(exercise)
    if not card or not measurements:
        return []

    rows: list[tuple[str, str]] = []
    for key, label, unit, decimals in card["metrics"]:
        if key not in measurements:
            continue
        val = measurements[key]
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            rows.append((label, "—"))
            continue
        if key == "completed_cycle":
            formatted = "Yes" if float(val) >= 0.5 else "No"
        elif key == "ankle_visibility_rate":
            formatted = f"{float(val) * 100.0:.0f}%"
        else:
            formatted = f"{float(val):.{decimals}f}{unit}"
        rows.append((label, formatted))
    return rows


def summarize_result_banner(result: AssessmentResult) -> tuple[str, str, str]:
    """Return ``(badge_text, color_hex, headline_text)`` for displaying an AssessmentResult."""
    if result.status == "assessed":
        score_txt = f"{result.score:.1f} / 100" if result.score is not None else "—"
        if result.is_correct:
            return ("CORRECT", GREEN, score_txt)
        return ("NEEDS WORK", AMBER, score_txt)
    if result.status == "wrong_exercise":
        return ("NOT VERIFIED", AMBER, "Try again")
    if result.status == "not_ready":
        return ("NOT READY", RED, "Adjust view")
    return ("IN PROGRESS", ACCENT, "Recording…")


def _safe_beep(freq: int = 880, dur_ms: int = 120) -> None:
    if winsound is None:
        return
    threading.Thread(target=lambda: winsound.Beep(freq, dur_ms), daemon=True).start()


def _draw_overlay_banner(
    canvas,
    text: str,
    bg_bgr: tuple[int, int, int] = (20, 28, 40),
    fg_bgr: tuple[int, int, int] = (245, 245, 245),
    y_top: int = 10,
    progress: float | None = None,
    bar_bgr: tuple[int, int, int] = (94, 197, 34),
) -> None:
    """Draw a clean semi-transparent instruction banner + optional progress bar."""
    h, w = canvas.shape[:2]
    bar_h = 46
    overlay = canvas.copy()
    cv2.rectangle(overlay, (14, y_top), (w - 14, y_top + bar_h), bg_bgr, -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    cv2.putText(
        canvas,
        text[:70],
        (26, y_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        fg_bgr,
        2,
        cv2.LINE_AA,
    )
    if progress is not None:
        p = max(0.0, min(1.0, progress))
        fill_w = int((w - 28) * p)
        cv2.rectangle(canvas, (14, y_top + bar_h - 5), (w - 14, y_top + bar_h), (60, 65, 75), -1)
        if fill_w > 0:
            cv2.rectangle(canvas, (14, y_top + bar_h - 5), (14 + fill_w, y_top + bar_h), bar_bgr, -1)


# ---------------------------------------------------------------------------
# Tkinter Desktop Application
# ---------------------------------------------------------------------------
class CactusExerciseApp(tk.Tk):
    """Multi-screen interactive exercise coaching, demo, timing & progress app."""

    def __init__(self, default_camera: int = 0) -> None:
        super().__init__()
        self.title("Cactus CV — Interactive Exercise Coach")
        self.geometry("1200x790")
        self.minsize(1020, 680)
        self.configure(bg=BG)

        self.progress = ProgressTracker()
        self.selected_exercise = tk.StringVar(value=SUPPORTED_EXERCISES[0])
        self.camera_var = tk.StringVar(value=str(default_camera))
        self.child_var = tk.StringVar(value=self.progress.list_children()[0])
        self.watch_demo_var = tk.BooleanVar(value=True)
        self.auto_start_var = tk.BooleanVar(value=True)

        # Runtime resources
        self._pipeline: ExerciseAssessmentPipeline | None = None
        self._cap: cv2.VideoCapture | None = None
        self._demo_cap: cv2.VideoCapture | None = None
        self._after_id: str | None = None
        self._demo_after_id: str | None = None
        self._stream_start: float = 0.0
        self._is_live_active: bool = False
        self._is_demo_active: bool = False
        self._recording: bool = False
        self._record_start: float = 0.0
        self._attempt_frames: list[PoseFrame] = []
        self._current_photo: ImageTk.PhotoImage | None = None
        self._card_frames: dict[str, tk.Frame] = {}

        # Coaching & smart timer helpers
        self._debouncer = CueDebouncer(min_hold_s=0.45)
        self._auto_sm = AutoStartStateMachine()
        self._go_flash_until: float = 0.0
        self._video_busy: bool = False

        self._root_frame = tk.Frame(self, bg=BG)
        self._root_frame.pack(fill="both", expand=True)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<space>", self._on_space_key)
        self.bind("<r>", self._on_reset_key)
        self.bind("<R>", self._on_reset_key)
        self.bind("<Escape>", self._on_escape_key)

        self._show_menu()

    # -- Resource helpers ---------------------------------------------------
    def _ensure_pipeline(self) -> ExerciseAssessmentPipeline:
        if self._pipeline is None:
            self._pipeline = ExerciseAssessmentPipeline()
        return self._pipeline

    def _stop_live(self) -> None:
        self._is_live_active = False
        self._recording = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _stop_demo(self) -> None:
        self._is_demo_active = False
        if self._demo_after_id is not None:
            try:
                self.after_cancel(self._demo_after_id)
            except tk.TclError:
                pass
            self._demo_after_id = None
        if self._demo_cap is not None:
            self._demo_cap.release()
            self._demo_cap = None

    def _clear_screen(self) -> None:
        for child in self._root_frame.winfo_children():
            child.destroy()

    def _on_close(self) -> None:
        self._stop_live()
        self._stop_demo()
        if self._pipeline is not None:
            self._pipeline.close()
            self._pipeline = None
        self.destroy()

    # -- Keyboard shortcuts -------------------------------------------------
    def _on_space_key(self, _event: tk.Event) -> None:
        if self._is_live_active:
            self._toggle_recording()

    def _on_reset_key(self, _event: tk.Event) -> None:
        if self._is_live_active:
            self._reset_session()

    def _on_escape_key(self, _event: tk.Event) -> None:
        if self._is_live_active or self._is_demo_active:
            self._show_menu()

    # -- Screen 1: Exercise Selector ---------------------------------------
    def _show_menu(self) -> None:
        self._stop_live()
        self._stop_demo()
        self._clear_screen()
        self._card_frames.clear()

        wrapper = tk.Frame(self._root_frame, bg=BG, padx=38, pady=28)
        wrapper.pack(fill="both", expand=True)

        # Header row
        top_row = tk.Frame(wrapper, bg=BG)
        top_row.pack(fill="x")
        left_h = tk.Frame(top_row, bg=BG)
        left_h.pack(side="left")
        tk.Label(
            left_h,
            text="Cactus CV — Interactive Exercise Coach",
            font=(FONT_FAMILY, 25, "bold"),
            fg=TEXT,
            bg=BG,
        ).pack(anchor="w")
        tk.Label(
            left_h,
            text="Pick an exercise, watch the demo, get live positioning coaching, and track child progress.",
            font=(FONT_FAMILY, 11),
            fg=TEXT_MUTED,
            bg=BG,
        ).pack(anchor="w", pady=(4, 0))

        tk.Button(
            top_row,
            text="Progress & Statistics",
            font=(FONT_FAMILY, 10, "bold"),
            bg=SURFACE_ALT,
            fg=ACCENT,
            activebackground=BORDER,
            activeforeground=TEXT,
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
            command=self._show_progress,
        ).pack(side="right", pady=6)

        # 3 Exercise Cards
        cards_row = tk.Frame(wrapper, bg=BG)
        cards_row.pack(fill="x", expand=True, pady=(24, 22))
        for col in range(3):
            cards_row.grid_columnconfigure(col, weight=1, uniform="cards")

        child_id = self.child_var.get().strip() or "Child_1"
        for col, ex_id in enumerate(SUPPORTED_EXERCISES):
            meta = EXERCISE_CARDS[ex_id]
            summary = self.progress.get_progress_summary(child_id, ex_id)

            card = tk.Frame(
                cards_row,
                bg=SURFACE,
                highlightthickness=3,
                highlightbackground=BORDER,
                padx=20,
                pady=20,
                cursor="hand2",
            )
            card.grid(row=0, column=col, sticky="nsew", padx=10, pady=4)
            self._card_frames[ex_id] = card

            lbl_angle = tk.Label(
                card,
                text=f"Camera: {meta['camera_angle']}",
                font=(FONT_FAMILY, 9, "bold"),
                fg=ACCENT,
                bg=SURFACE_ALT,
                padx=8,
                pady=3,
            )
            lbl_angle.pack(anchor="w")

            lbl_title = tk.Label(card, text=meta["title"], font=(FONT_FAMILY, 17, "bold"), fg=TEXT, bg=SURFACE)
            lbl_title.pack(anchor="w", pady=(12, 2))

            lbl_sub = tk.Label(card, text=meta["subtitle"], font=(FONT_FAMILY, 10), fg=TEXT_MUTED, bg=SURFACE)
            lbl_sub.pack(anchor="w", pady=(0, 12))

            lbl_desc = tk.Label(
                card,
                text=meta["instructions"],
                font=(FONT_FAMILY, 9),
                fg="#cbd5e1",
                bg=SURFACE,
                justify="left",
                anchor="w",
            )
            lbl_desc.pack(anchor="w", fill="x", pady=(0, 14))

            stat_str = (
                f"Best: {summary['best_score']:.1f}  ·  {summary['trend_label']}"
                if summary["best_score"] is not None
                else "No attempts logged yet"
            )
            lbl_stat = tk.Label(card, text=stat_str, font=(FONT_FAMILY, 9, "bold"), fg=GREEN if summary["best_score"] else TEXT_MUTED, bg=SURFACE)
            lbl_stat.pack(anchor="w")

            for widget in (card, lbl_angle, lbl_title, lbl_sub, lbl_desc, lbl_stat):
                widget.bind("<Button-1>", lambda _e, eid=ex_id: self._select_card(eid))
                widget.bind("<Double-Button-1>", lambda _e, eid=ex_id: self._quick_start(eid))

        self._refresh_card_borders()

        # Options & Launch Bar
        controls = tk.Frame(wrapper, bg=SURFACE, padx=20, pady=16, highlightthickness=1, highlightbackground=BORDER)
        controls.pack(fill="x", pady=(0, 12))

        tk.Label(controls, text="Child ID:", font=(FONT_FAMILY, 10, "bold"), fg=TEXT_MUTED, bg=SURFACE).pack(side="left", padx=(0, 6))
        child_box = ttk.Combobox(controls, textvariable=self.child_var, values=self.progress.list_children(), width=12)
        child_box.pack(side="left", padx=(0, 18))

        tk.Label(controls, text="Camera:", font=(FONT_FAMILY, 10, "bold"), fg=TEXT_MUTED, bg=SURFACE).pack(side="left", padx=(0, 6))
        ttk.Combobox(controls, textvariable=self.camera_var, values=("0", "1", "2"), width=4, state="readonly").pack(side="left", padx=(0, 18))

        tk.Checkbutton(
            controls, text="Watch Demo First", variable=self.watch_demo_var,
            bg=SURFACE, fg=TEXT, selectcolor=SURFACE_ALT, activebackground=SURFACE, activeforeground=TEXT,
            font=(FONT_FAMILY, 9),
        ).pack(side="left", padx=(0, 12))

        tk.Checkbutton(
            controls, text="Auto-Start Timer (Hands-Free)", variable=self.auto_start_var,
            bg=SURFACE, fg=TEXT, selectcolor=SURFACE_ALT, activebackground=SURFACE, activeforeground=TEXT,
            font=(FONT_FAMILY, 9),
        ).pack(side="left", padx=(0, 16))

        actions = tk.Frame(wrapper, bg=BG)
        actions.pack(fill="x", pady=(4, 14))

        tk.Button(
            actions,
            text="Start Exercise Session",
            font=(FONT_FAMILY, 12, "bold"),
            bg=ACCENT_DARK,
            fg="white",
            activebackground=ACCENT,
            activeforeground=BG,
            relief="flat",
            padx=26,
            pady=11,
            cursor="hand2",
            command=self._launch_selected_exercise,
        ).pack(side="left", padx=(0, 12))

        tk.Button(
            actions,
            text="Assess Recorded Video…",
            font=(FONT_FAMILY, 11),
            bg=SURFACE_ALT,
            fg=TEXT,
            activebackground=BORDER,
            activeforeground=TEXT,
            relief="flat",
            padx=18,
            pady=11,
            cursor="hand2",
            command=self._choose_and_assess_video,
        ).pack(side="left")

        tk.Label(
            wrapper,
            text="Note: Objective movement-feature summary for educational and screening support only. Not a medical diagnosis.",
            font=(FONT_FAMILY, 9),
            fg=TEXT_MUTED,
            bg=BG,
        ).pack(anchor="w")

    def _select_card(self, ex_id: str) -> None:
        self.selected_exercise.set(ex_id)
        self._refresh_card_borders()

    def _quick_start(self, ex_id: str) -> None:
        self.selected_exercise.set(ex_id)
        self._refresh_card_borders()
        self._launch_selected_exercise()

    def _refresh_card_borders(self) -> None:
        active = self.selected_exercise.get()
        for ex_id, frame in self._card_frames.items():
            bg_col = SURFACE_ALT if ex_id == active else SURFACE
            frame.configure(highlightbackground=ACCENT if ex_id == active else BORDER, bg=bg_col)
            for child in frame.winfo_children():
                if isinstance(child, tk.Label) and not child.cget("text").startswith("Camera:"):
                    child.configure(bg=bg_col)

    def _launch_selected_exercise(self) -> None:
        if self.watch_demo_var.get():
            self._show_demo(self.selected_exercise.get())
        else:
            self._start_live_session()

    # -- Screen 2: Pre-Exercise Demo Video Player ---------------------------
    def _show_demo(self, ex_id: str) -> None:
        self._stop_live()
        self._stop_demo()
        self._clear_screen()

        demo_paths = ensure_demo_videos()
        demo_path = demo_paths[ex_id]
        meta = EXERCISE_CARDS[ex_id]

        header = tk.Frame(self._root_frame, bg=SURFACE, padx=20, pady=12, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x")
        tk.Button(
            header, text="← Back", font=(FONT_FAMILY, 10, "bold"),
            bg=SURFACE_ALT, fg=TEXT, relief="flat", padx=14, pady=6, cursor="hand2",
            command=self._show_menu,
        ).pack(side="left")
        tk.Label(
            header, text=f"Watch Demo: {meta['title']}  ({meta['camera_angle']})",
            font=(FONT_FAMILY, 15, "bold"), fg=TEXT, bg=SURFACE,
        ).pack(side="left", padx=18)

        body = tk.Frame(self._root_frame, bg=BG, padx=36, pady=24)
        body.pack(fill="both", expand=True)

        self._demo_label = tk.Label(body, bg="#020617")
        self._demo_label.pack(pady=(0, 16))

        tk.Label(
            body, text=meta["instructions"].replace("\n", "  "),
            font=(FONT_FAMILY, 11), fg="#cbd5e1", bg=BG, wraplength=780, justify="center",
        ).pack(pady=(0, 18))

        btn_row = tk.Frame(body, bg=BG)
        btn_row.pack()
        tk.Button(
            btn_row, text="Replay Demo", font=(FONT_FAMILY, 11),
            bg=SURFACE_ALT, fg=TEXT, relief="flat", padx=18, pady=10, cursor="hand2",
            command=lambda: self._restart_demo_cap(demo_path),
        ).pack(side="left", padx=8)
        tk.Button(
            btn_row, text="I'm Ready — Start Camera", font=(FONT_FAMILY, 12, "bold"),
            bg=GREEN, fg=BG, activebackground="#4ade80", relief="flat", padx=26, pady=10, cursor="hand2",
            command=self._start_live_session,
        ).pack(side="left", padx=8)

        self._restart_demo_cap(demo_path)
        self._is_demo_active = True
        self._update_demo_frame()

    def _restart_demo_cap(self, demo_path: Path) -> None:
        if self._demo_cap is not None:
            self._demo_cap.release()
        self._demo_cap = cv2.VideoCapture(str(demo_path))

    def _update_demo_frame(self) -> None:
        if not self._is_demo_active or self._demo_cap is None:
            return
        ok, frame_bgr = self._demo_cap.read()
        if not ok:
            self._demo_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame_bgr = self._demo_cap.read()
        if ok:
            rgb = cv2.cvtColor(cv2.resize(frame_bgr, (720, 472)), cv2.COLOR_BGR2RGB)
            self._current_photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self._demo_label.configure(image=self._current_photo)
        self._demo_after_id = self.after(33, self._update_demo_frame)

    # -- Screen 3: Active Session (Live Coach + Timer + Results) ------------
    def _build_session_screen(self, ex_id: str, live_mode: bool) -> None:
        self._clear_screen()
        meta = EXERCISE_CARDS[ex_id]

        header = tk.Frame(self._root_frame, bg=SURFACE, padx=20, pady=12, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x")

        tk.Button(
            header, text="← Change Exercise", font=(FONT_FAMILY, 10, "bold"),
            bg=SURFACE_ALT, fg=TEXT, relief="flat", padx=14, pady=6, cursor="hand2",
            command=self._show_menu,
        ).pack(side="left")

        title_box = tk.Frame(header, bg=SURFACE)
        title_box.pack(side="left", padx=18)
        tk.Label(title_box, text=f"{meta['title']}  ·  {self.child_var.get().strip() or 'Child_1'}", font=(FONT_FAMILY, 15, "bold"), fg=TEXT, bg=SURFACE).pack(anchor="w")
        tk.Label(title_box, text=f"Recommended: {meta['camera_angle']}  ·  Anti-jitter Full Pose Model", font=(FONT_FAMILY, 9), fg=TEXT_MUTED, bg=SURFACE).pack(anchor="w")

        self._readiness_badge = tk.Label(header, text="ALIGNING…" if live_mode else "VIDEO MODE", font=(FONT_FAMILY, 10, "bold"), fg=BG, bg=ACCENT, padx=14, pady=5)
        self._readiness_badge.pack(side="right")

        body = tk.Frame(self._root_frame, bg=BG, padx=18, pady=14)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        self._video_label = tk.Label(left, bg="#020617", fg=TEXT_MUTED, text="Opening camera…" if live_mode else "Analyzing video…", font=(FONT_FAMILY, 13))
        self._video_label.pack(fill="both", expand=True)

        self._cue_label = tk.Label(left, text=meta["instructions"].replace("\n", " "), font=(FONT_FAMILY, 11, "bold"), fg=TEXT, bg=SURFACE, padx=14, pady=10, anchor="w", justify="left")
        self._cue_label.pack(fill="x", pady=(10, 0))

        right = tk.Frame(body, bg=SURFACE, padx=18, pady=16, highlightthickness=1, highlightbackground=BORDER)
        right.grid(row=0, column=1, sticky="nsew")

        if live_mode:
            btn_row = tk.Frame(right, bg=SURFACE)
            btn_row.pack(fill="x", pady=(0, 12))
            self._record_btn = tk.Button(
                btn_row, text="Start Attempt (Space)", font=(FONT_FAMILY, 11, "bold"),
                bg=ACCENT_DARK, fg="white", relief="flat", padx=12, pady=9, cursor="hand2",
                command=self._toggle_recording,
            )
            self._record_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
            tk.Button(
                btn_row, text="Reset (R)", font=(FONT_FAMILY, 10),
                bg=SURFACE_ALT, fg=TEXT, relief="flat", padx=12, pady=9, cursor="hand2",
                command=self._reset_session,
            ).pack(side="right")

        score_card = tk.Frame(right, bg=SURFACE_ALT, padx=16, pady=12)
        score_card.pack(fill="x", pady=(0, 10))
        self._verdict_badge = tk.Label(score_card, text="WAITING", font=(FONT_FAMILY, 10, "bold"), fg=BG, bg=TEXT_MUTED, padx=10, pady=3)
        self._verdict_badge.pack(anchor="w")
        self._score_label = tk.Label(score_card, text="— / 100", font=(FONT_FAMILY, 26, "bold"), fg=TEXT, bg=SURFACE_ALT)
        self._score_label.pack(anchor="w", pady=(6, 2))
        self._mode_label = tk.Label(score_card, text="Follow the live coach on the left — timer starts automatically when positioned!", font=(FONT_FAMILY, 9), fg=TEXT_MUTED, bg=SURFACE_ALT, wraplength=330, justify="left")
        self._mode_label.pack(anchor="w")

        self._saved_label = tk.Label(right, text="", font=(FONT_FAMILY, 9, "bold"), fg=GREEN, bg=SURFACE)
        self._saved_label.pack(anchor="w", pady=(0, 6))

        tk.Label(right, text="Feedback", font=(FONT_FAMILY, 11, "bold"), fg=TEXT, bg=SURFACE).pack(anchor="w", pady=(2, 4))
        self._feedback_text = tk.Label(right, text="• No attempt scored yet.", font=(FONT_FAMILY, 9), fg="#cbd5e1", bg=SURFACE, justify="left", anchor="nw", wraplength=340)
        self._feedback_text.pack(fill="x", pady=(0, 10))

        tk.Label(right, text="Key Measurements", font=(FONT_FAMILY, 11, "bold"), fg=TEXT, bg=SURFACE).pack(anchor="w", pady=(2, 4))
        self._metrics_frame = tk.Frame(right, bg=SURFACE)
        self._metrics_frame.pack(fill="both", expand=True)

        tk.Button(
            right, text="View Child Progress →", font=(FONT_FAMILY, 10, "bold"),
            bg=SURFACE_ALT, fg=ACCENT, relief="flat", padx=12, pady=7, cursor="hand2",
            command=self._show_progress,
        ).pack(fill="x", pady=(8, 0))

    def _start_live_session(self) -> None:
        self._stop_demo()
        ex_id = self.selected_exercise.get()
        cam_idx = int(self.camera_var.get())
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", f"Could not open camera index {cam_idx}.")
            return

        self._cap = cap
        try:
            pipeline = self._ensure_pipeline()
            pipeline.reset_stream_state()
        except Exception as exc:
            self._stop_live()
            messagebox.showerror("Startup Error", f"Failed to initialize MediaPipe model:\n{exc}")
            return

        ex_cfg = pipeline.cfg.get("exercises", {}).get(ex_id, {})
        sess_cfg = pipeline.cfg.get("session", {})
        self._auto_sm = AutoStartStateMachine(
            ready_hold_s=float(sess_cfg.get("ready_hold_s", 1.5)),
            countdown_s=float(sess_cfg.get("countdown_s", 3.0)),
            record_window_s=float(ex_cfg.get("timed_window_s", 6.0)),
        )
        self._debouncer.reset()
        self._attempt_frames.clear()
        self._recording = False
        self._is_live_active = True
        self._stream_start = time.monotonic()

        self._build_session_screen(ex_id, live_mode=True)
        self._update_live_frame()

    def _finish_and_score_attempt(self) -> None:
        self._recording = False
        ex_id = self.selected_exercise.get()
        res = self._ensure_pipeline().assess_pose_sequence(self._attempt_frames, ex_id)
        child_id = self.child_var.get().strip() or "Child_1"
        self.progress.log_attempt(child_id, res)
        summary = self.progress.get_progress_summary(child_id, ex_id)
        self._display_result(res, saved_summary=summary)
        if hasattr(self, "_record_btn") and self._record_btn.winfo_exists():
            self._record_btn.configure(text="Start Attempt (Space)", bg=ACCENT_DARK)
        _safe_beep(1040, 180)

    def _update_live_frame(self) -> None:
        if not self._is_live_active or self._cap is None:
            return
        ok, frame_bgr = self._cap.read()
        if not ok:
            self._after_id = self.after(50, self._update_live_frame)
            return

        frame_bgr = cv2.flip(frame_bgr, 1)
        now_s = time.monotonic()
        ts = now_s - self._stream_start
        ex_id = self.selected_exercise.get()

        pipeline = self._ensure_pipeline()
        pose, readiness = pipeline.process_frame(frame_bgr, ts)
        coach = evaluate_live_positioning(pose, readiness, ex_id, min_vis=pipeline.min_visibility)
        canvas = draw_skeleton(frame_bgr, pose)

        # Smart hands-free timer transitions
        if self.auto_start_var.get() and self._auto_sm.state != "COMPLETED":
            ev = self._auto_sm.update(coach.ready_to_start, now_s)
            if ev == "countdown_tick":
                _safe_beep(660, 80)
            elif ev == "recording_started":
                self._attempt_frames.clear()
                self._recording = True
                self._record_start = now_s
                self._go_flash_until = now_s + 0.65
                self._record_btn.configure(text="Stop & Score (Space)", bg=RED)
                _safe_beep(990, 160)
            elif ev == "recording_completed":
                self._finish_and_score_attempt()

        # Overlay guidance banner + countdown
        if self._recording:
            elapsed = now_s - self._record_start
            if pose is not None:
                self._attempt_frames.append(pose)
            form_cue = evaluate_live_form_cue(pose, ex_id, elapsed, self._attempt_frames)
            cue_display = self._debouncer.update(form_cue, now_s)
            prog = min(1.0, elapsed / max(self._auto_sm.record_window_s, 1.0)) if self.auto_start_var.get() else None
            _draw_overlay_banner(canvas, cue_display, bg_bgr=(30, 35, 95), fg_bgr=(245, 255, 245), progress=prog, bar_bgr=(80, 225, 130))
            self._readiness_badge.configure(text=f"REC  {elapsed:.1f} s", bg=RED, fg="white")
            self._cue_label.configure(text=cue_display)
            if now_s < self._go_flash_until:
                h, w = canvas.shape[:2]
                cv2.putText(canvas, "GO!", (w // 2 - 70, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (80, 235, 130), 7, cv2.LINE_AA)
        elif self.auto_start_var.get() and self._auto_sm.state == "COUNTDOWN":
            num = str(self._auto_sm.countdown_value)
            h, w = canvas.shape[:2]
            cv2.circle(canvas, (w // 2, h // 2 - 10), 68, (20, 28, 40), -1, cv2.LINE_AA)
            cv2.circle(canvas, (w // 2, h // 2 - 10), 68, (56, 189, 248), 5, cv2.LINE_AA)
            cv2.putText(canvas, num, (w // 2 - 22, h // 2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (255, 255, 255), 6, cv2.LINE_AA)
            _draw_overlay_banner(canvas, f"Get ready… starting in {num}", bg_bgr=(20, 50, 75), fg_bgr=(255, 245, 180))
            self._readiness_badge.configure(text=f"START IN {num}", bg=ACCENT, fg=BG)
            self._cue_label.configure(text=f"Starting in {num}… hold your position!")
        else:
            cue_display = self._debouncer.update(coach.primary_cue, now_s)
            if self._auto_sm.state == "COMPLETED":
                _draw_overlay_banner(canvas, "Attempt scored! Press R or Start Attempt for next try.", bg_bgr=(25, 65, 55))
                self._readiness_badge.configure(text="SCORED", bg=GREEN, fg=BG)
                self._cue_label.configure(text="Attempt scored! Press R or Start Attempt for next try.")
            elif self._auto_sm.state == "READY_LOCK" and self.auto_start_var.get():
                _draw_overlay_banner(canvas, "Great position! Hold still to start…", bg_bgr=(25, 65, 35), progress=self._auto_sm.progress, bar_bgr=(80, 225, 130))
                self._readiness_badge.configure(text="LOCKING…", bg=GREEN, fg=BG)
                self._cue_label.configure(text=cue_display)
            elif coach.ready_to_start:
                _draw_overlay_banner(canvas, "Ready! Press Space or wait for timer.", bg_bgr=(25, 65, 35))
                self._readiness_badge.configure(text="READY", bg=GREEN, fg=BG)
                self._cue_label.configure(text=cue_display)
            else:
                _draw_overlay_banner(canvas, cue_display, bg_bgr=(30, 45, 85), fg_bgr=(140, 225, 255))
                self._readiness_badge.configure(text="ADJUST POSITION", bg=AMBER, fg=BG)
                self._cue_label.configure(text=cue_display)

        target_w = max(self._video_label.winfo_width(), 520)
        target_h = max(self._video_label.winfo_height(), 390)
        h, w = canvas.shape[:2]
        scale = min(target_w / max(w, 1), target_h / max(h, 1))
        rgb = cv2.cvtColor(cv2.resize(canvas, (max(1, int(w * scale)), max(1, int(h * scale)))), cv2.COLOR_BGR2RGB)
        self._current_photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._video_label.configure(image=self._current_photo, text="")

        self._after_id = self.after(15, self._update_live_frame)

    def _toggle_recording(self) -> None:
        if not self._is_live_active:
            return
        if not self._recording:
            self._attempt_frames.clear()
            self._recording = True
            self._record_start = time.monotonic()
            self._auto_sm.state = "RECORDING"
            self._auto_sm._phase_start = self._record_start
            self._record_btn.configure(text="Stop & Score (Space)", bg=RED)
            self._verdict_badge.configure(text="RECORDING", bg=RED, fg="white")
            self._score_label.configure(text="Recording…")
        else:
            self._auto_sm.state = "COMPLETED"
            self._finish_and_score_attempt()

    def _reset_session(self) -> None:
        self._recording = False
        self._attempt_frames.clear()
        self._auto_sm.reset()
        self._debouncer.reset()
        if self._pipeline is not None:
            self._pipeline.reset_stream_state()
        if hasattr(self, "_record_btn") and self._record_btn.winfo_exists():
            self._record_btn.configure(text="Start Attempt (Space)", bg=ACCENT_DARK)
        if hasattr(self, "_verdict_badge") and self._verdict_badge.winfo_exists():
            self._verdict_badge.configure(text="WAITING", bg=TEXT_MUTED, fg=BG)
            self._score_label.configure(text="— / 100")
            self._saved_label.configure(text="")
            self._feedback_text.configure(text="• Ready for a fresh attempt!")
            for w in self._metrics_frame.winfo_children():
                w.destroy()

    # -- Recorded video assessment -----------------------------------------
    def _choose_and_assess_video(self) -> None:
        if self._video_busy:
            messagebox.showinfo("Busy", "A video analysis is already running. Please wait.")
            return
        file_path = filedialog.askopenfilename(
            title="Select Exercise Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self._video_busy = True
        ex_id = self.selected_exercise.get()
        child_id = self.child_var.get().strip() or "Child_1"
        self._build_session_screen(ex_id, live_mode=False)
        self._video_label.configure(text=f"Analyzing:\n{Path(file_path).name}\n\nPlease wait…")

        def _worker() -> None:
            try:
                res = self._ensure_pipeline().assess_video(file_path, target_exercise=ex_id)
                self.progress.log_attempt(child_id, res)
                summary = self.progress.get_progress_summary(child_id, ex_id)
                self.after(0, lambda: self._on_video_done(file_path, res, summary))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Video Error", str(exc)) or self._show_menu())
            finally:
                self._video_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_video_done(self, file_path: str, res: AssessmentResult, summary: dict[str, Any]) -> None:
        if not self._video_label.winfo_exists():
            return
        self._readiness_badge.configure(text="DONE", bg=GREEN, fg=BG)
        self._video_label.configure(text=f"Finished assessing:\n{Path(file_path).name}")
        self._display_result(res, saved_summary=summary)

    # -- Render AssessmentResult -------------------------------------------
    def _display_result(self, res: AssessmentResult, saved_summary: dict[str, Any] | None = None) -> None:
        badge_txt, badge_color, headline = summarize_result_banner(res)
        self._verdict_badge.configure(text=badge_txt, bg=badge_color, fg=BG)
        self._score_label.configure(text=headline)

        mode_parts = [f"Mode: {res.assessment_mode}"]
        if res.ml_probability_correct is not None:
            mode_parts.append(f"ML: {res.ml_probability_correct * 100.0:.0f}%")
        if res.data_quality_score is not None:
            mode_parts.append(f"Quality: {res.data_quality_score:.0f}% ({res.reliability or 'n/a'})")
        self._mode_label.configure(text="  ·  ".join(mode_parts))

        if saved_summary is not None:
            best = saved_summary.get("best_score")
            best_txt = f"  ·  Best: {best:.1f}" if best is not None else ""
            self._saved_label.configure(text=f"Saved attempt #{saved_summary['total_attempts']}{best_txt}  ·  {saved_summary['trend_label']}")

        self._feedback_text.configure(
            text="\n".join(f"• {line}" for line in res.feedback) if res.feedback else "• Assessment complete."
        )
        for w in self._metrics_frame.winfo_children():
            w.destroy()
        for row_idx, (label, value) in enumerate(format_measurement_rows(res.exercise, res.measurements)):
            row_bg = SURFACE_ALT if row_idx % 2 == 0 else SURFACE
            r = tk.Frame(self._metrics_frame, bg=row_bg, padx=10, pady=4)
            r.pack(fill="x", pady=1)
            tk.Label(r, text=label, font=(FONT_FAMILY, 9), fg=TEXT_MUTED, bg=row_bg).pack(side="left")
            tk.Label(r, text=value, font=(FONT_FAMILY, 9, "bold"), fg=TEXT, bg=row_bg).pack(side="right")

    # -- Screen 4: Progress & Statistics Dashboard -------------------------
    def _show_progress(self) -> None:
        self._stop_live()
        self._stop_demo()
        self._clear_screen()

        header = tk.Frame(self._root_frame, bg=SURFACE, padx=20, pady=12, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x")
        tk.Button(
            header, text="← Back to Menu", font=(FONT_FAMILY, 10, "bold"),
            bg=SURFACE_ALT, fg=TEXT, relief="flat", padx=14, pady=6, cursor="hand2",
            command=self._show_menu,
        ).pack(side="left")
        tk.Label(header, text="Child Progress & Statistics", font=(FONT_FAMILY, 15, "bold"), fg=TEXT, bg=SURFACE).pack(side="left", padx=18)

        tk.Button(
            header, text="Export CSV…", font=(FONT_FAMILY, 10, "bold"),
            bg=ACCENT_DARK, fg="white", relief="flat", padx=14, pady=6, cursor="hand2",
            command=self._export_progress_csv,
        ).pack(side="right")

        filter_bar = tk.Frame(self._root_frame, bg=BG, padx=26, pady=12)
        filter_bar.pack(fill="x")
        tk.Label(filter_bar, text="Child ID:", font=(FONT_FAMILY, 10, "bold"), fg=TEXT_MUTED, bg=BG).pack(side="left", padx=(0, 6))
        c_box = ttk.Combobox(filter_bar, textvariable=self.child_var, values=self.progress.list_children(), width=14)
        c_box.pack(side="left", padx=(0, 18))
        tk.Label(filter_bar, text="Exercise:", font=(FONT_FAMILY, 10, "bold"), fg=TEXT_MUTED, bg=BG).pack(side="left", padx=(0, 6))
        e_box = ttk.Combobox(filter_bar, textvariable=self.selected_exercise, values=list(SUPPORTED_EXERCISES), width=18, state="readonly")
        e_box.pack(side="left", padx=(0, 12))
        tk.Button(
            filter_bar, text="Refresh", font=(FONT_FAMILY, 9, "bold"),
            bg=SURFACE_ALT, fg=TEXT, relief="flat", padx=12, pady=5, cursor="hand2",
            command=self._show_progress,
        ).pack(side="left")
        c_box.bind("<<ComboboxSelected>>", lambda _e: self._show_progress())
        e_box.bind("<<ComboboxSelected>>", lambda _e: self._show_progress())

        child_id = self.child_var.get().strip() or "Child_1"
        ex_id = self.selected_exercise.get()
        summary = self.progress.get_progress_summary(child_id, ex_id)

        # KPI Cards
        kpi_row = tk.Frame(self._root_frame, bg=BG, padx=22)
        kpi_row.pack(fill="x", pady=(0, 12))
        for col in range(4):
            kpi_row.grid_columnconfigure(col, weight=1, uniform="kpi")
        kpis = [
            ("Total Attempts", str(summary["total_attempts"]), TEXT),
            ("Pass Rate", f"{summary['pass_rate_pct']:.0f}%" if summary["pass_rate_pct"] is not None else "—", GREEN),
            ("Best Score", f"{summary['best_score']:.1f}" if summary["best_score"] is not None else "—", ACCENT),
            ("Progress Trend", summary["trend_label"], GREEN if (summary["score_trend_delta"] or 0) >= 3 else TEXT),
        ]
        for col, (lbl, val, col_hex) in enumerate(kpis):
            card = tk.Frame(kpi_row, bg=SURFACE, padx=16, pady=12, highlightthickness=1, highlightbackground=BORDER)
            card.grid(row=0, column=col, sticky="ew", padx=6)
            tk.Label(card, text=lbl, font=(FONT_FAMILY, 9), fg=TEXT_MUTED, bg=SURFACE).pack(anchor="w")
            tk.Label(card, text=val, font=(FONT_FAMILY, 16, "bold"), fg=col_hex, bg=SURFACE).pack(anchor="w", pady=(3, 0))

        # Chart area (Matplotlib embedded in Tk)
        chart_frame = tk.Frame(self._root_frame, bg=SURFACE, padx=12, pady=10, highlightthickness=1, highlightbackground=BORDER)
        chart_frame.pack(fill="both", expand=True, padx=26, pady=(0, 12))

        fig = Figure(figsize=(8.6, 3.2), dpi=100, facecolor=SURFACE)
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        for ax in (ax1, ax2):
            ax.set_facecolor(BG)
            ax.tick_params(colors=TEXT_MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(BORDER)

        scores = summary["scores"]
        xs = list(range(1, len(scores) + 1))
        if scores:
            ax1.plot(xs, scores, marker="o", color=ACCENT, linewidth=2.2)
            ax1.axhline(65, color=GREEN, linestyle="--", linewidth=1, alpha=0.7, label="Target")
            ax1.set_ylim(0, 105)
        else:
            ax1.text(0.5, 0.5, "No scored attempts yet", color=TEXT_MUTED, ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title(f"{EXERCISE_CARDS[ex_id]['title']} — Score Over Time", color=TEXT, fontsize=10)
        ax1.set_xlabel("Attempt #", color=TEXT_MUTED, fontsize=8)
        ax1.set_ylabel("Score (0–100)", color=TEXT_MUTED, fontsize=8)

        pm_vals = summary["primary_metric_values"]
        px = [i + 1 for i, v in enumerate(pm_vals) if v is not None]
        py = [v for v in pm_vals if v is not None]
        if py:
            ax2.plot(px, py, marker="s", color=GREEN, linewidth=2.2)
        else:
            ax2.text(0.5, 0.5, "No metric history yet", color=TEXT_MUTED, ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title(summary["primary_metric_label"], color=TEXT, fontsize=10)
        ax2.set_xlabel("Attempt #", color=TEXT_MUTED, fontsize=8)

        fig.tight_layout(pad=2.0)
        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        # Recent attempts list
        recent_box = tk.Frame(self._root_frame, bg=SURFACE, padx=14, pady=10, highlightthickness=1, highlightbackground=BORDER)
        recent_box.pack(fill="x", padx=26, pady=(0, 18))
        tk.Label(recent_box, text="Recent Attempts", font=(FONT_FAMILY, 10, "bold"), fg=TEXT, bg=SURFACE).pack(anchor="w", pady=(0, 4))
        rows = self.progress.get_attempts(child_id, exercise=ex_id, limit=6)
        if not rows:
            tk.Label(recent_box, text="No recorded attempts yet. Start an exercise to track progress!", font=(FONT_FAMILY, 9), fg=TEXT_MUTED, bg=SURFACE).pack(anchor="w")
        else:
            for r in reversed(rows[-6:]):
                score_s = f"{r['score']:.1f}/100" if r["score"] is not None else "—"
                pm_s = f"{r['primary_metric_value']:.2f}" if r["primary_metric_value"] is not None else "—"
                verdict = "PASS" if r["is_correct"] is True else ("NEEDS WORK" if r["is_correct"] is False else r["status"].upper())
                line = f"{r['timestamp_utc'].replace('T', ' ')}   |   {verdict:<10}   |   Score: {score_s:<8}   |   {summary['primary_metric_label']}: {pm_s}"
                tk.Label(recent_box, text=line, font=("Consolas", 9), fg="#cbd5e1", bg=SURFACE).pack(anchor="w")

    def _export_progress_csv(self) -> None:
        out_path = filedialog.asksaveasfilename(
            title="Export Progress CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"{self.child_var.get().strip() or 'Child_1'}_progress.csv",
        )
        if not out_path:
            return
        self.progress.export_csv(out_path, child_id=self.child_var.get().strip() or None)
        messagebox.showinfo("Export Complete", f"Progress saved to:\n{out_path}")


def launch_app(default_camera: int = 0) -> None:
    """Create and run the interactive Cactus CV desktop exercise coach."""
    app = CactusExerciseApp(default_camera=default_camera)
    app.mainloop()
