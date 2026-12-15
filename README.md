# VisionQA Pipeline

[![CI](https://github.com/xg0m/vision-qa-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/xg0m/vision-qa-pipeline/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Production-oriented **Image Quality Audit & Object-Detection QA Platform** built with **Python**, **FastAPI**, **NumPy/Pillow**, **SQLite**, and an interactive **HTML5 Canvas Review Dashboard**.

Designed to automate dataset and inference quality assurance for real-world Computer Vision workflows (e.g., retail shelf recognition, visual inspection, and annotation QA) by catching blurry, under/over-exposed, or low-resolution images before they degrade downstream ML models, and quantifying detector performance via exact IoU, Precision, Recall, and F1 metrics.

---

## Architecture

```mermaid
flowchart LR
    UI["Interactive Canvas QA UI<br/>(Upload & BBox Inspector)"] -->|REST / Multipart| API["FastAPI Service<br/>(Pydantic v2 Validation)"]
    API --> Q["Image Quality Analyzer<br/>(Laplacian Blur, Luminance, Clipping)"]
    API --> E["Detection Evaluator<br/>(Greedy IoU Matching, P/R/F1)"]
    Q --> DB[("SQLite WAL Store<br/>Audit History & Defect Stats")]
    E --> DB
    DB --> STATS["/api/v1/stats & /api/v1/audits"]
```

---

## Key Features

- **Automated Image Quality Gate (`POST /api/v1/quality/analyze`)**
  - Sharpness scoring using 2D discrete **Laplacian variance** on grayscale luminance arrays.
  - Exposure & dynamic range checks: mean brightness, contrast standard deviation, and dark/bright pixel clipping ratios.
  - Minimum resolution checks with deterministic `PASS` / `WARN` / `FAIL` verdicts and structured defect codes.
- **Object Detection Evaluation (`POST /api/v1/detections/evaluate`)**
  - Exact Intersection over Union (**IoU**) computation with configurable threshold (default `0.50`).
  - Confidence-sorted greedy matching across classes to compute **TP / FP / FN**, **Precision**, **Recall**, **F1-score**, **Mean IoU**, and per-class breakdowns.
- **Interactive Canvas Review UI (`GET /`)**
  - Inspect ground-truth vs. predicted bounding boxes visually on an HTML5 canvas, run sample shelf-recognition audits in one click, or upload real PNG/JPEG frames directly from the browser.
- **Persistence & Observability (`GET /api/v1/audits`, `GET /api/v1/stats`)**
  - Parameterized SQLite storage in WAL mode tracking pass rates, failure breakdown, and recent audit runs.
- **Engineering Quality**
  - Strict Pydantic v2 schemas, automated `pytest` unit + API integration tests, `ruff` linting, Dockerfile + `docker-compose.yml`, and GitHub Actions CI.

---

## API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service liveness check |
| `GET` | `/` | Interactive Canvas QA Review UI |
| `POST` | `/api/v1/quality/analyze` | Upload PNG/JPEG image for blur, exposure & resolution audit |
| `POST` | `/api/v1/detections/evaluate` | Evaluate predicted vs. ground-truth bounding boxes (IoU, P/R/F1) |
| `GET` | `/api/v1/audits` | List recent quality & detection audit records |
| `GET` | `/api/v1/stats` | Aggregate pass rates, average sharpness, and defect counts |

---

## Quick Start

### Local Development
```bash
git clone https://github.com/xg0m/vision-qa-pipeline.git
cd vision-qa-pipeline
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000` for the Canvas QA UI or `http://127.0.0.1:8000/docs` for Swagger/OpenAPI.

### Docker
```bash
docker compose up --build
```

### Run Tests & Linter
```bash
ruff check .
pytest -v
```

---

## Engineering Decisions

- **NumPy + Pillow for deterministic CV metrics:** Keeps the container lightweight (~150 MB vs. >600 MB with full desktop OpenCV builds) while providing fast, reproducible Laplacian sharpness and histogram clipping calculations across Linux/macOS/Windows CI runners.
- **App Factory Pattern (`create_app`):** Allows isolated temporary SQLite databases during `pytest` runs with zero cross-test state leakage.
- **Structured defect taxonomy:** Returns machine-readable failure codes (`LOW_RESOLUTION`, `MOTION_BLUR`, `UNDEREXPOSED`, `OVEREXPOSED`, `LOW_CONTRAST`) so upstream ingestion pipelines can route rejected frames automatically.
