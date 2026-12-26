"""Deterministic image preprocessing for OCR (Pillow only, no OpenCV).

The pipeline does not stack every transformation. Defaults are conservative:

* grayscale is applied;
* autocontrast is applied;
* Otsu thresholding is applied only when the grayscale contrast is low;
* denoising and deskewing are opt-in.

Every applied step is recorded in ``steps`` so OCR output can be reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageFilter, ImageOps, ImageStat
from pydantic import BaseModel, ConfigDict, Field


class PreprocessOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grayscale: bool = True
    autocontrast: bool = True
    threshold: str = "auto"  # none | auto | otsu
    denoise: bool = False
    deskew: bool = False
    max_deskew_angle: float = 5.0
    min_dimension_px: int = 0


@dataclass
class PreprocessResult:
    image: Image.Image
    steps: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    deskew_angle: float = 0.0

    def metadata(self) -> dict[str, Any]:
        return {
            "steps": list(self.steps),
            "warnings": list(self.warnings),
            "deskew_angle": round(self.deskew_angle, 2),
        }


def to_grayscale(image: Image.Image) -> Image.Image:
    return image.convert("L")


def apply_autocontrast(image: Image.Image) -> Image.Image:
    return ImageOps.autocontrast(image, cutoff=1)


def _otsu_threshold(gray: Image.Image) -> int:
    histogram = gray.histogram()[:256]
    total = sum(histogram)
    if total == 0:
        return 127
    sum_all = sum(index * count for index, count in enumerate(histogram))
    sum_background = 0.0
    weight_background = 0
    best_variance = -1.0
    best_threshold = 127
    for threshold, count in enumerate(histogram):
        weight_background += count
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += threshold * count
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        variance = (
            weight_background
            * weight_foreground
            * (mean_background - mean_foreground) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold
    return best_threshold


def otsu_threshold(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    threshold = _otsu_threshold(gray)
    return gray.point(lambda value: 255 if value > threshold else 0, mode="L")


def denoise(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.MedianFilter(size=3))


def resize_if_small(image: Image.Image, *, min_dimension: int) -> Image.Image:
    if min_dimension <= 0:
        return image
    width, height = image.size
    if min(width, height) >= min_dimension:
        return image
    scale = min_dimension / max(1, min(width, height))
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.Resampling.LANCZOS,
    )


def estimate_skew_angle(image: Image.Image, *, max_angle: float = 5.0) -> float:
    """Estimate skew with a projection-profile variance heuristic.

    The image is downscaled, rotated over a bounded range and the angle that
    maximises row-projection variance is selected. This is a heuristic, not a
    trained model; it is disabled by default.
    """

    gray = image.convert("L")
    width, height = gray.size
    if width == 0 or height == 0:
        return 0.0
    scale = min(1.0, 800.0 / width)
    small = gray.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.Resampling.BILINEAR,
    )
    best_angle = 0.0
    best_score = -1.0
    step = 0.5
    angle = -max_angle
    while angle <= max_angle + 1e-9:
        rotated = small.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        data = rotated.tobytes()
        row_width = rotated.width
        scores = []
        for start in range(0, len(data), row_width):
            row = data[start : start + row_width]
            scores.append(sum(1 for value in row if value < 160))
        mean = sum(scores) / max(1, len(scores))
        variance = sum((value - mean) ** 2 for value in scores) / max(1, len(scores))
        if variance > best_score:
            best_score = variance
            best_angle = angle
        angle += step
    return round(best_angle, 2)


def deskew(image: Image.Image, *, max_angle: float = 5.0) -> tuple[Image.Image, float]:
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < 0.25:
        return image, 0.0
    return (
        image.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=255,
        ),
        angle,
    )


def bound_pixels(image: Image.Image, *, max_pixels: int) -> tuple[Image.Image, bool]:
    width, height = image.size
    pixels = width * height
    if pixels <= max_pixels:
        return image, False
    scale = (max_pixels / pixels) ** 0.5
    resized = image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.Resampling.LANCZOS,
    )
    return resized, True


def preprocess_image(
    image: Image.Image,
    options: PreprocessOptions | None = None,
    *,
    max_pixels: int = 40_000_000,
) -> PreprocessResult:
    opts = options or PreprocessOptions()
    result = PreprocessResult(image=image)

    bounded, resized = bound_pixels(result.image, max_pixels=max_pixels)
    result.image = bounded
    if resized:
        result.steps.append("pixel_bound")
        result.warnings.append(
            f"IMAGE_DOWNSCALED: limite {max_pixels} pixels appliquee."
        )

    if opts.grayscale:
        result.image = to_grayscale(result.image)
        result.steps.append("grayscale")

    if opts.autocontrast:
        result.image = apply_autocontrast(result.image)
        result.steps.append("autocontrast")

    if opts.threshold in {"auto", "otsu"}:
        apply = opts.threshold == "otsu"
        if opts.threshold == "auto":
            stddev = ImageStat.Stat(result.image).stddev[0] if result.image.size else 0.0
            apply = stddev < 50.0
            if not apply:
                result.warnings.append(
                    "OTSU_SKIPPED: contraste suffisant (stddev >= 50)."
                )
        if apply:
            result.image = otsu_threshold(result.image)
            result.steps.append("otsu_threshold")

    if opts.denoise:
        result.image = denoise(result.image)
        result.steps.append("median_denoise")

    if opts.min_dimension_px:
        before = result.image.size
        result.image = resize_if_small(
            result.image, min_dimension=opts.min_dimension_px
        )
        if result.image.size != before:
            result.steps.append("upscale_small_image")

    if opts.deskew:
        result.image, angle = deskew(result.image, max_angle=opts.max_deskew_angle)
        result.deskew_angle = angle
        if angle:
            result.steps.append(f"deskew_{angle:+.2f}deg")
        else:
            result.warnings.append("DESKEW_SKIPPED: angle estime nul.")

    return result


__all__ = [
    "PreprocessOptions",
    "PreprocessResult",
    "apply_autocontrast",
    "bound_pixels",
    "denoise",
    "deskew",
    "estimate_skew_angle",
    "otsu_threshold",
    "preprocess_image",
    "resize_if_small",
    "to_grayscale",
]
