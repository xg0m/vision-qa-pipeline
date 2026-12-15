from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from app.evaluator import evaluate_detections
from app.quality import analyze_image_bytes
from app.schemas import (
    AuditSummary,
    DetectionEvaluationRequest,
    DetectionMetrics,
    ImageQualityReport,
    QualityThresholds,
)
from app.storage import AuditStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(db_path: str | Path | None = None) -> FastAPI:
    resolved_db = db_path or os.getenv("VISION_QA_DB_PATH", "data/vision_qa.db")
    store = AuditStore(resolved_db)

    application = FastAPI(
        title="VisionQA Pipeline",
        description="Automated image quality audit & object-detection QA platform.",
        version="1.0.0",
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "vision-qa-pipeline"}

    @application.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return "<h1>VisionQA Pipeline API</h1><p>Open <a href='/docs'>/docs</a>.</p>"
        return index_file.read_text(encoding="utf-8")

    @application.post("/api/v1/quality/analyze", response_model=ImageQualityReport)
    async def analyze_quality(
        file: UploadFile = File(...),
        min_width: int = Query(default=640, ge=16),
        min_height: int = Query(default=480, ge=16),
        min_sharpness: float = Query(default=80.0, ge=0.0),
    ) -> ImageQualityReport:
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        thresholds = QualityThresholds(
            min_width=min_width,
            min_height=min_height,
            min_sharpness=min_sharpness,
        )
        try:
            report = analyze_image_bytes(
                data=payload,
                filename=file.filename or "uploaded_image",
                thresholds=thresholds,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        report.audit_id = store.save_quality_audit(report)
        return report

    @application.post("/api/v1/detections/evaluate", response_model=DetectionMetrics)
    def evaluate_detection_run(req: DetectionEvaluationRequest) -> DetectionMetrics:
        metrics = evaluate_detections(
            image_id=req.image_id,
            ground_truth=req.ground_truth,
            predictions=req.predictions,
            iou_threshold=req.iou_threshold,
        )
        metrics.audit_id = store.save_detection_audit(metrics)
        return metrics

    @application.get("/api/v1/audits")
    def list_audits(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, list[dict[str, Any]]]:
        return store.list_recent_audits(limit=limit)

    @application.get("/api/v1/stats", response_model=AuditSummary)
    def get_stats() -> AuditSummary:
        return store.get_summary()

    return application


app = create_app()
