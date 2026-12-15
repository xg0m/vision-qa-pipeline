from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.evaluator import compute_iou, evaluate_detections
from app.main import create_app
from app.quality import analyze_image_bytes
from app.schemas import BoundingBox


def _make_png_bytes(arr: np.ndarray) -> bytes:
    img = Image.fromarray(arr.astype(np.uint8), mode="L")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sharp_checkerboard(width: int = 640, height: int = 480) -> bytes:
    y, x = np.indices((height, width))
    pattern = (((x // 16) + (y // 16)) % 2) * 140 + 55
    return _make_png_bytes(pattern)


def _uniform_image(width: int = 640, height: int = 480, value: int = 120) -> bytes:
    arr = np.full((height, width), value, dtype=np.uint8)
    return _make_png_bytes(arr)


def test_sharp_well_exposed_image_passes() -> None:
    report = analyze_image_bytes(_sharp_checkerboard(), "sharp.png")
    assert report.verdict == "PASS"
    assert report.defects == []
    assert report.sharpness_score > 100.0


def test_blurry_low_contrast_and_small_image_fails() -> None:
    report = analyze_image_bytes(_uniform_image(320, 240, 20), "bad.png")
    assert report.verdict == "FAIL"
    assert "LOW_RESOLUTION" in report.defects
    assert "MOTION_BLUR" in report.defects
    assert "UNDEREXPOSED" in report.defects
    assert "LOW_CONTRAST" in report.defects


def test_compute_iou_exact_values() -> None:
    a = BoundingBox(label="item", x1=0, y1=0, x2=100, y2=100)
    b = BoundingBox(label="item", x1=50, y1=0, x2=150, y2=100)
    c = BoundingBox(label="item", x1=200, y1=200, x2=250, y2=250)

    assert round(compute_iou(a, a), 4) == 1.0
    assert round(compute_iou(a, b), 4) == round(5000 / 15000, 4)
    assert compute_iou(a, c) == 0.0


def test_evaluate_detections_greedy_class_matching() -> None:
    gt = [
        BoundingBox(label="bottle", x1=10, y1=10, x2=110, y2=110),
        BoundingBox(label="box", x1=200, y1=10, x2=300, y2=110),
    ]
    preds = [
        BoundingBox(label="bottle", x1=15, y1=15, x2=115, y2=115, confidence=0.95),
        BoundingBox(label="bottle", x1=12, y1=12, x2=112, y2=112, confidence=0.60),
        BoundingBox(label="box", x1=400, y1=400, x2=450, y2=450, confidence=0.80),
    ]

    metrics = evaluate_detections("img_01", gt, preds, iou_threshold=0.5)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 2
    assert metrics.false_negatives == 1
    assert round(metrics.precision, 4) == round(1 / 3, 4)
    assert round(metrics.recall, 4) == 0.5
    assert metrics.matches[0].confidence == 0.95


def test_api_end_to_end_quality_detection_and_stats(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "test.db")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200

    res_q = client.post(
        "/api/v1/quality/analyze",
        files={"file": ("shelf.png", _sharp_checkerboard(), "image/png")},
    )
    assert res_q.status_code == 200
    body_q = res_q.json()
    assert body_q["verdict"] == "PASS"
    assert body_q["audit_id"] == 1

    res_d = client.post(
        "/api/v1/detections/evaluate",
        json={
            "image_id": "frame_01",
            "iou_threshold": 0.5,
            "ground_truth": [{"label": "sku", "x1": 0, "y1": 0, "x2": 100, "y2": 100}],
            "predictions": [
                {"label": "sku", "x1": 5, "y1": 5, "x2": 100, "y2": 100, "confidence": 0.9}
            ],
        },
    )
    assert res_d.status_code == 200
    assert res_d.json()["f1_score"] == 1.0

    stats = client.get("/api/v1/stats").json()
    assert stats["total_quality_audits"] == 1
    assert stats["quality_pass_rate"] == 1.0
    assert stats["total_detection_audits"] == 1
    assert stats["avg_f1_score"] == 1.0

    bad = client.post(
        "/api/v1/quality/analyze",
        files={"file": ("corrupt.png", b"not-a-real-image", "image/png")},
    )
    assert bad.status_code == 400
