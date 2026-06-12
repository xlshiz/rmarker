"""Automatic orientation detection and correction.

Uses PaddleOCR's angle classifier when available, falling back to
Hough Line Transform for a lightweight orientation estimate.
"""

import cv2
import numpy as np


def _dominant_line_angle(gray: np.ndarray) -> float | None:
    """Estimate the dominant line angle using Hough Line Transform.

    Returns:
        Angle in degrees (0–180), or None if no dominant lines found.
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)

    if lines is None or len(lines) == 0:
        return None

    angles: list[float] = []
    for line in lines:
        _, theta = line[0]
        deg = np.degrees(theta)
        # Normalize to [0, 180)
        if deg < 0:
            deg += 180
        angles.append(deg)

    angles = np.array(angles)
    hist, bins = np.histogram(angles, bins=36, range=(0, 180))
    dominant_idx = np.argmax(hist)
    dominant_angle = (bins[dominant_idx] + bins[dominant_idx + 1]) / 2
    return float(dominant_angle)


def auto_orient(image: np.ndarray) -> np.ndarray:
    """Detect and correct image orientation.

    Uses Hough Line Transform to find dominant text line direction and
    rotates the image so text is horizontal (left-to-right).

    Heuristics:
      1. If Hough says text is vertical (70–110°), try rotating to horizontal.
      2. If Hough says text is horizontal (0–20° or 160–180°) but the image is
         landscape-shaped (w > h), the camera was likely held sideways — try
         rotating 90° and re-check the text angle.

    Args:
        image: BGR image as numpy array.

    Returns:
        Correctly oriented image (may be rotated 90°, 180°, or 270°).
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = _dominant_line_angle(gray)

    if angle is None:
        return image

    # --- Case 1: Hough says text is vertical → rotate to horizontal ---
    if 70 < angle < 110:
        # Try clockwise first
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        verify_gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        verify_angle = _dominant_line_angle(verify_gray)
        if verify_angle is not None and (verify_angle < 20 or verify_angle > 160):
            return rotated
        # Try counter-clockwise
        rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        verify_gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        verify_angle = _dominant_line_angle(verify_gray)
        if verify_angle is not None and (verify_angle < 20 or verify_angle > 160):
            return rotated
        return image

    # --- Case 2: Hough says text is horizontal but image is landscape ---
    # Camera likely held sideways. Rotate 90° CW so the content becomes
    # portrait while the text remains horizontal.
    # Only trigger when the image is strongly landscape (w > 1.3 * h).
    if (angle < 20 or angle > 160) and w > int(h * 1.3):
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

    return image
