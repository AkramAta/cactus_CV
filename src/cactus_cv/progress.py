"""Persistent SQLite progress tracking & statistics per child and exercise.

Stores only anonymized ``child_id`` strings and numeric movement measurements
(zero raw videos or faces) in ``data/progress/progress.db`` (git-ignored).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

from cactus_cv.schema import AssessmentResult

DEFAULT_DB_PATH = Path("data/progress/progress.db")

PRIMARY_METRIC_BY_EXERCISE: dict[str, tuple[str, str, bool]] = {
    # (measurement_key, display_label, lower_is_better)
    "single_leg_stance": ("hold_duration_s", "Hold Duration (s)", False),
    "squat": ("min_knee_angle_deg", "Min Knee Angle (deg)", True),
    "jump_in_place": ("flight_time_s", "Flight Time (s)", False),
}


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


class ProgressTracker:
    """Logs exercise attempts and computes progress trends over time."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    child_id TEXT NOT NULL,
                    exercise TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verified INTEGER NOT NULL,
                    is_correct INTEGER,
                    score REAL,
                    ml_probability_correct REAL,
                    assessment_mode TEXT,
                    primary_metric_name TEXT,
                    primary_metric_value REAL,
                    measurements_json TEXT,
                    feedback_json TEXT
                )
                """
            )
            conn.commit()

    def log_attempt(self, child_id: str, result: AssessmentResult, timestamp_utc: str | None = None) -> int:
        """Save one AssessmentResult row and return its database row ID."""
        clean_child = child_id.strip() or "Child_1"
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")

        metric_info = PRIMARY_METRIC_BY_EXERCISE.get(result.exercise)
        pm_name = metric_info[0] if metric_info else None
        pm_val = _clean_float(result.measurements.get(pm_name)) if pm_name else None

        clean_meas = {k: _clean_float(v) for k, v in result.measurements.items()}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO attempts (
                    timestamp_utc, child_id, exercise, status, verified, is_correct,
                    score, ml_probability_correct, assessment_mode,
                    primary_metric_name, primary_metric_value,
                    measurements_json, feedback_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    clean_child,
                    result.exercise,
                    result.status,
                    1 if result.verified else 0,
                    None if result.is_correct is None else (1 if result.is_correct else 0),
                    _clean_float(result.score),
                    _clean_float(result.ml_probability_correct),
                    result.assessment_mode,
                    pm_name,
                    pm_val,
                    json.dumps(clean_meas),
                    json.dumps(result.feedback),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_children(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT child_id FROM attempts ORDER BY child_id").fetchall()
        children = [r["child_id"] for r in rows]
        return children if children else ["Child_1"]

    def get_attempts(
        self,
        child_id: str,
        exercise: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM attempts WHERE child_id = ?"
        params: list[Any] = [child_id.strip() or "Child_1"]
        if exercise:
            query += " AND exercise = ?"
            params.append(exercise)
        query += " ORDER BY id ASC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["verified"] = bool(d["verified"])
            d["is_correct"] = None if d["is_correct"] is None else bool(d["is_correct"])
            d["measurements"] = json.loads(d["measurements_json"] or "{}")
            d["feedback"] = json.loads(d["feedback_json"] or "[]")
            out.append(d)
        return out

    def get_progress_summary(self, child_id: str, exercise: str) -> dict[str, Any]:
        """Compute summary KPIs and progression trend for one child & exercise."""
        rows = self.get_attempts(child_id, exercise=exercise, limit=500)
        assessed = [r for r in rows if r["status"] == "assessed" and r["score"] is not None]
        scores = [float(r["score"]) for r in assessed]
        passes = sum(1 for r in assessed if r["is_correct"] is True)

        if not scores:
            return {
                "child_id": child_id,
                "exercise": exercise,
                "total_attempts": len(rows),
                "assessed_attempts": 0,
                "pass_rate_pct": None,
                "best_score": None,
                "latest_score": None,
                "avg_score": None,
                "score_trend_delta": None,
                "trend_label": "Not enough data",
                "scores": [],
                "primary_metric_label": PRIMARY_METRIC_BY_EXERCISE.get(exercise, ("", "Metric", False))[1],
                "primary_metric_values": [],
            }

        if len(scores) >= 4:
            mid = len(scores) // 2
            delta = (sum(scores[mid:]) / len(scores[mid:])) - (sum(scores[:mid]) / len(scores[:mid]))
        elif len(scores) >= 2:
            delta = scores[-1] - scores[0]
        else:
            delta = None

        if delta is None:
            trend_label = "Baseline logged"
        elif delta >= 3.0:
            trend_label = f"Improving (+{delta:.1f})"
        elif delta <= -3.0:
            trend_label = f"Needs support ({delta:.1f})"
        else:
            trend_label = f"Steady ({delta:+.1f})"

        pm_info = PRIMARY_METRIC_BY_EXERCISE.get(exercise, ("", "Metric", False))
        pm_vals = [r["primary_metric_value"] for r in assessed]

        return {
            "child_id": child_id,
            "exercise": exercise,
            "total_attempts": len(rows),
            "assessed_attempts": len(assessed),
            "pass_rate_pct": round(100.0 * passes / len(assessed), 1),
            "best_score": round(max(scores), 1),
            "latest_score": round(scores[-1], 1),
            "avg_score": round(sum(scores) / len(scores), 1),
            "score_trend_delta": round(delta, 1) if delta is not None else None,
            "trend_label": trend_label,
            "scores": scores,
            "primary_metric_label": pm_info[1],
            "primary_metric_values": pm_vals,
        }

    def export_csv(self, output_path: str | Path, child_id: str | None = None) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            if child_id:
                rows = conn.execute(
                    "SELECT * FROM attempts WHERE child_id = ? ORDER BY id ASC",
                    (child_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM attempts ORDER BY id ASC").fetchall()

        fields = [
            "id", "timestamp_utc", "child_id", "exercise", "status",
            "verified", "is_correct", "score", "ml_probability_correct",
            "assessment_mode", "primary_metric_name", "primary_metric_value",
            "measurements_json", "feedback_json",
        ]
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in fields})
        return out
