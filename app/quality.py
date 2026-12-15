from __future__ import annotations

from io import BytesIO
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.schemas import ImageQualityReport, QualityThresholds


def compute_laplacian_variance(gray: np.ndarray) -> float:
    """Compute sharpness using discrete 4-neighbor 2D Laplacian variance."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


def analyze_image_bytes(
    data: bytes,
    filename: str,
    thresholds: QualityThresholds | None = None,
) -> ImageQualityReport:
    """Inspect uploaded image bytes for resolution, focus blur, exposure, and contrast."""
    cfg = thresholds or QualityThresholds()
    try:
        with Image.open(BytesIO(data)) as img:
            img_format = (img.format or "UNKNOWN").upper()
            width, height = img.size
            gray_img = img.convert("L")
            gray = np.asarray(gray_img, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {filename}") from exc

    sharpness = compute_laplacian_variance(gray)
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    dark_clipping = float(np.mean(gray <= 10.0))
    bright_clipping = float(np.mean(gray >= 245.0))

    defects: list[str] = []
    hard_fail = False

    if width < cfg.min_width or height < cfg.min_height:
        defects.append("LOW_RESOLUTION")
        hard_fail = True

    if sharpness < cfg.min_sharpness:
        defects.append("MOTION_BLUR")
        if sharpness < cfg.min_sharpness * 0.5:
            hard_fail = True

    if mean_brightness < cfg.min_brightness or dark_clipping > cfg.max_clipping_ratio:
        defects.append("UNDEREXPOSED")
        if mean_brightness < cfg.min_brightness * 0.65:
            hard_fail = True

    if mean_brightness > cfg.max_brightness or bright_clipping > cfg.max_clipping_ratio:
        defects.append("OVEREXPOSED")
        if mean_brightness > 235.0:
            hard_fail = True

    if contrast_std < cfg.min_contrast:
        defects.append("LOW_CONTRAST")

    verdict: Literal["PASS", "WARN", "FAIL"]
    if not defects:
        verdict = "PASS"
    elif hard_fail or len(defects) >= 2:
        verdict = "FAIL"
    else:
        verdict = "WARN"

    return ImageQualityReport(
        filename=filename,
        width=width,
        height=height,
        format=img_format,
        sharpness_score=round(sharpness, 2),
        mean_brightness=round(mean_brightness, 2),
        contrast_std=round(contrast_std, 2),
        dark_clipping_ratio=round(dark_clipping, 4),
        bright_clipping_ratio=round(bright_clipping, 4),
        verdict=verdict,
        defects=defects,
    )
