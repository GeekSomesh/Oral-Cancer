"""No-reference image-quality metrics and the quality gate that produces AMBER ("poor image").

All metrics are computed on a working copy whose long side is at most WORK_SIDE pixels
(never upscaled), so values are comparable between phone photos and web images.
Thresholds live in QualityThresholds; data-driven values chosen in the EDA notebook are
saved to models/triage_config.json and loaded at inference time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image

WORK_SIDE = 512


@dataclass
class QualityThresholds:
    min_side_px: int = 128          # shorter side of the original image (models upsample to >= 224)
    min_brightness: float = 40.0    # mean gray level (0-255)
    max_brightness: float = 225.0
    max_dark_frac: float = 0.60     # share of pixels with gray < 20
    max_bright_frac: float = 0.35   # share of clipped highlights (gray > 245)
    min_contrast: float = 18.0      # std of gray levels
    min_sharpness: float = 35.0     # variance of the Laplacian (blur detector)
    min_colorfulness: float = 8.0   # Hasler-Suesstrunk colourfulness (grayscale ~ 0)

    def to_dict(self):
        return asdict(self)


def quality_metrics(img: Image.Image) -> dict:
    """Compute quality metrics for an RGB PIL image."""
    w, h = img.size
    work = img.copy()
    if max(w, h) > WORK_SIDE:
        work.thumbnail((WORK_SIDE, WORK_SIDE), Image.Resampling.BICUBIC)
    rgb = np.asarray(work, dtype=np.float32)
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    # redness: share of pixels that are reddish/pink (typical oral mucosa) in HSV space
    hue, sat, val = hsv[..., 0].astype(np.int32), hsv[..., 1], hsv[..., 2]
    reddish = ((hue <= 12) | (hue >= 160)) & (sat >= 50) & (val >= 50)

    return dict(
        width=w,
        height=h,
        min_side=min(w, h),
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        dark_frac=float((gray < 20).mean()),
        bright_frac=float((gray > 245).mean()),
        sharpness=float(lap.var()),
        colorfulness=colorfulness,
        saturation=float(sat.mean()),
        red_frac=float(reddish.mean()),
    )


def quality_gate(metrics: dict, th: QualityThresholds) -> list[str]:
    """Return a list of human-readable problems; an empty list means the image is accepted."""
    issues = []
    if metrics["min_side"] < th.min_side_px:
        issues.append(f"Resolution too low ({metrics['width']}x{metrics['height']} px). "
                      f"Use the phone's main camera; the shorter side should be at least {th.min_side_px} px.")
    if metrics["brightness"] < th.min_brightness or metrics["dark_frac"] > th.max_dark_frac:
        issues.append("Image too dark / under-exposed. Use good light (daylight or the phone torch) aimed into the mouth.")
    if metrics["brightness"] > th.max_brightness or metrics["bright_frac"] > th.max_bright_frac:
        issues.append("Image over-exposed or strong glare. Avoid direct flash reflection; move the light slightly to the side.")
    if metrics["contrast"] < th.min_contrast:
        issues.append("Very low contrast (washed-out or hazy image). Clean the lens and retake.")
    if metrics["sharpness"] < th.min_sharpness:
        issues.append("Image is blurry / out of focus. Hold the phone steady, tap to focus on the area of concern and retake.")
    if metrics["colorfulness"] < th.min_colorfulness:
        issues.append("Image looks grayscale / colour information is missing. A normal colour (RGB) photo is required.")
    return issues
