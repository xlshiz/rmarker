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
) -> list[tuple[str, int, int, int, int]]:
    """Detect highlighted regions in an image by color segmentation.

    For each configured highlight color, the function:
      1. Converts the image to HSV and thresholds by the color range.
      2. Applies morphological close to fill in text "holes" (the
         dark text inside the highlighted region).
      3. Applies morphological open to remove small noise.
      4. Dilates horizontally to connect fragments on the same line.
      5. Finds contours and returns bounding rectangles.

    Args:
        image: BGR image as numpy array.
        color_configs: Dict mapping color name → ColorConfig with HSV thresholds.
        min_area_ratio: Minimum region area as fraction of total image area.

    Returns:
        List of (color_name, x, y, w, h) tuples for each detected region.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    min_area = int(height * width * min_area_ratio)

    all_regions: list[tuple[str, int, int, int, int]] = []

    for color_name, cfg in color_configs.items():
        lower = np.array(cfg.hsv_lower, dtype=np.uint8)
        upper = np.array(cfg.hsv_upper, dtype=np.uint8)

        # Create binary mask for this color range
        mask = cv2.inRange(hsv, lower, upper)

        if np.count_nonzero(mask) == 0:
            continue

        # Morphological close: fill text holes within highlighted areas
        # Wide kernel horizontally to bridge text characters
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        # Morphological open: remove small isolated noise specks
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

        # Horizontal dilation: connect nearby segments on the same text line
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
        mask = cv2.dilate(mask, kernel_dilate, iterations=1)

        # Find contours of connected highlighted regions
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(contour)

            # Highlighted text lines are wider than tall; skip thin artifacts
            if bw > bh * 1.2 or bh > bw * 1.2:
                all_regions.append((color_name, x, y, bw, bh))

    return _expand_v_bboxes(all_regions)


def _expand_v_bboxes(
    regions: list[tuple[str, int, int, int, int]],
    padding: int = 3
) -> list[tuple[str, int, int, int, int]]:
    """Add vertical padding to bounding boxes for OCR headroom."""
    new_regions = []
    for name, x, y, w, h in regions:
        new_regions.append((name, x, max(0, y-padding), w, h + 2*padding))
    return new_regions


def draw_highlight_regions(
    image: np.ndarray,
    regions: list[tuple[str, int, int, int, int]],
    color_map: dict[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Draw bounding boxes on a copy of the image for debugging / preview.

    Args:
        image: BGR image.
        regions: List of (color_name, x, y, w, h) tuples.
        color_map: Optional mapping of color name → BGR drawing color.

    Returns:
        Image with bounding boxes drawn.
    """
    if color_map is None:
        color_map = {
            "yellow": (0, 255, 255),
            "pink": (203, 192, 255),
            "green": (0, 255, 0),
            "blue": (255, 0, 0),
        }

    output = image.copy()
    for color_name, x, y, w, h in regions:
        bgr = color_map.get(color_name, (255, 255, 255))
        cv2.rectangle(output, (x, y), (x + w, y + h), bgr, 2)

    return output
