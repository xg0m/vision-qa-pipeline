from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from app.schemas import AuditSummary, DetectionMetrics, ImageQualityReport


class AuditStore:
    """Lightweight SQLite persistence layer for image quality and detection QA runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS quality_audits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    sharpness_score REAL NOT NULL,
                    mean_brightness REAL NOT NULL,
                    contrast_std REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    defects_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS detection_audits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id TEXT NOT NULL,
                    iou_threshold REAL NOT NULL,
                    true_positives INTEGER NOT NULL,
                    false_positives INTEGER NOT NULL,
                    false_negatives INTEGER NOT NULL,
                    precision REAL NOT NULL,
                    recall REAL NOT NULL,
                    f1_score REAL NOT NULL,
                    mean_iou REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )

    def save_quality_audit(self, report: ImageQualityReport) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO quality_audits (
                    filename, width, height, sharpness_score,
                    mean_brightness, contrast_std, verdict, defects_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.filename,
                    report.width,
                    report.height,
                    report.sharpness_score,
                    report.mean_brightness,
                    report.contrast_std,
                    report.verdict,
                    json.dumps(report.defects),
                ),
            )
            return int(cur.lastrowid)

    def save_detection_audit(self, metrics: DetectionMetrics) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detection_audits (
                    image_id, iou_threshold, true_positives, false_positives,
                    false_negatives, precision, recall, f1_score, mean_iou
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.image_id,
                    metrics.iou_threshold,
                    metrics.true_positives,
                    metrics.false_positives,
                    metrics.false_negatives,
                    metrics.precision,
                    metrics.recall,
                    metrics.f1_score,
                    metrics.mean_iou,
                ),
            )
            return int(cur.lastrowid)

    def list_recent_audits(self, limit: int = 20) -> dict[str, list[dict[str, Any]]]:
        with self._connect() as conn:
            q_rows = conn.execute(
                """
                SELECT id, filename, width, height, sharpness_score, verdict, defects_json, created_at
                FROM quality_audits ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            d_rows = conn.execute(
                """
                SELECT id, image_id, precision, recall, f1_score, mean_iou, created_at
                FROM detection_audits ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()

        quality_items = []
        for row in q_rows:
            item = dict(row)
            item["defects"] = json.loads(item.pop("defects_json"))
            quality_items.append(item)

        return {
            "quality_audits": quality_items,
            "detection_audits": [dict(row) for row in d_rows],
        }

    def get_summary(self) -> AuditSummary:
        with self._connect() as conn:
            q_rows = conn.execute(
                "SELECT verdict, sharpness_score, defects_json FROM quality_audits"
            ).fetchall()
            d_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(AVG(f1_score), 0.0) AS avg_f1 FROM detection_audits"
            ).fetchone()

        total_q = len(q_rows)
        pass_count = sum(1 for r in q_rows if r["verdict"] == "PASS")
        avg_sharpness = (
            round(sum(float(r["sharpness_score"]) for r in q_rows) / total_q, 2)
            if total_q
            else 0.0
        )
        defect_counter: Counter[str] = Counter()
        for row in q_rows:
            defect_counter.update(json.loads(row["defects_json"]))

        return AuditSummary(
            total_quality_audits=total_q,
            quality_pass_rate=round(pass_count / total_q, 4) if total_q else 0.0,
            avg_sharpness=avg_sharpness,
            defect_counts=dict(defect_counter),
            total_detection_audits=int(d_row["cnt"]),
            avg_f1_score=round(float(d_row["avg_f1"]), 4),
        )
