from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class BoundingBox(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)
    x1: float = Field(..., ge=0.0)
    y1: float = Field(..., ge=0.0)
    x2: float = Field(..., ge=0.0)
    y2: float = Field(..., ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_coordinates(self) -> BoundingBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box must satisfy x2 > x1 and y2 > y1")
        return self


class QualityThresholds(BaseModel):
    min_width: int = Field(default=640, ge=16)
    min_height: int = Field(default=480, ge=16)
    min_sharpness: float = Field(default=80.0, ge=0.0)
    min_brightness: float = Field(default=45.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=215.0, ge=0.0, le=255.0)
    max_clipping_ratio: float = Field(default=0.18, ge=0.0, le=1.0)
    min_contrast: float = Field(default=22.0, ge=0.0)


class ImageQualityReport(BaseModel):
    audit_id: int | None = None
    filename: str
    width: int
    height: int
    format: str
    sharpness_score: float
    mean_brightness: float
    contrast_std: float
    dark_clipping_ratio: float
    bright_clipping_ratio: float
    verdict: Literal["PASS", "WARN", "FAIL"]
    defects: list[str]


class DetectionEvaluationRequest(BaseModel):
    image_id: str = Field(..., min_length=1, max_length=128)
    iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    ground_truth: list[BoundingBox]
    predictions: list[BoundingBox]


class ClassMetric(BaseModel):
    label: str
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float


class MatchedPair(BaseModel):
    label: str
    gt_index: int
    pred_index: int
    iou: float
    confidence: float


class DetectionMetrics(BaseModel):
    audit_id: int | None = None
    image_id: str
    iou_threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    mean_iou: float
    matches: list[MatchedPair]
    per_class: list[ClassMetric]


class AuditSummary(BaseModel):
    total_quality_audits: int
    quality_pass_rate: float
    avg_sharpness: float
    defect_counts: dict[str, int]
    total_detection_audits: int
    avg_f1_score: float
