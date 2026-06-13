"""HSV color segmentation for detecting highlighter pen marks.

Converts the image to HSV, applies per-color thresholding, then uses
morphological operations to fill text "holes" in the highlight region
and extract clean bounding boxes.
"""

import cv2
import numpy as np

from rmarker.config import ColorConfig


def detect_highlights(
    image: np.ndarray,
    color_configs: dict[str, ColorConfig],
    min_area_ratio: float = 0.0001,
) -> list[tuple[int, int, int, int]]:
    """Detect highlighted regions in an image by color segmentation.

    Merges all configured highlight color ranges into a single mask,
    then applies morphological operations and contour detection.

    Args:
        image: BGR image as numpy array.
        color_configs: Dict mapping color name → ColorConfig with HSV thresholds.
        min_area_ratio: Minimum region area as fraction of total image area.

    Returns:
        List of (x, y, w, h) tuples for each detected region.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    min_area = int(height * width * min_area_ratio)

    # Merge all color ranges into a single mask
    combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for cfg in color_configs.values():
        lower = np.array(cfg.hsv_lower, dtype=np.uint8)
        upper = np.array(cfg.hsv_upper, dtype=np.uint8)
        combined_mask = cv2.bitwise_or(combined_mask, cv2.inRange(hsv, lower, upper))

    if np.count_nonzero(combined_mask) == 0:
        return []

    # Morphological close: fill text holes within highlighted areas
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_close)

    # Morphological open: remove small isolated noise specks
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open)

    # Horizontal dilation: connect nearby segments on the same text line
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
    combined_mask = cv2.dilate(combined_mask, kernel_dilate, iterations=1)

    # Find contours of connected highlighted regions
    contours, _ = cv2.findContours(
        combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    all_regions: list[tuple[int, int, int, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)

        # Highlighted text lines are wider than tall; skip thin artifacts
        if bw > bh * 1.2 or bh > bw * 1.2:
            all_regions.append((x, y, bw, bh))

    return _expand_v_bboxes(all_regions)


def _expand_v_bboxes(
    regions: list[tuple[int, int, int, int]],
    padding: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Add vertical padding to bounding boxes for OCR headroom."""
    return [(x, max(0, y - padding), w, h + 2 * padding) for x, y, w, h in regions]


def draw_highlight_regions(
    image: np.ndarray,
    regions: list[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw bounding boxes on a copy of the image for debugging / preview."""
    output = image.copy()
    for x, y, w, h in regions:
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
    return output
