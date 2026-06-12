"""Perspective correction for phone-captured book pages.

Detects the page boundary using edge/contour analysis and applies
a four-point perspective transform to produce a flat, rectangular image.
"""

import cv2
import numpy as np


def _order_corner_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")

    # sum (x+y): smallest → top-left, largest → bottom-right
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # diff (y-x): smallest → top-right, largest → bottom-left
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def deskew(image: np.ndarray) -> np.ndarray | None:
    """Detect page boundary and apply perspective correction.

    Uses Canny edge detection + contour approximation to find the largest
    quadrilateral (the page), then warps it to a rectangle.

    Args:
        image: BGR image as numpy array.

    Returns:
        Deskewed image, or None if no valid quadrilateral was found.
    """
    orig = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Mild blur to reduce noise, then edge detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    # Find external contours
    contours, _ = cv2.findContours(
        edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Sort by area descending — the page should be the largest contour
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Minimum fraction of image area a valid page quadrilateral must cover
    min_page_area_ratio = 0.1
    min_page_area = int(image.shape[0] * image.shape[1] * min_page_area_ratio)

    for contour in contours[:5]:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype("float32")
            area = cv2.contourArea(approx)
            if area < min_page_area:
                continue

            # Order corners consistently
            rect = _order_corner_points(pts)
            tl, tr, br, bl = rect

            # Compute output dimensions
            width_a = np.linalg.norm(br - bl)
            width_b = np.linalg.norm(tr - tl)
            max_width = max(int(width_a), int(width_b))

            height_a = np.linalg.norm(tr - br)
            height_b = np.linalg.norm(tl - bl)
            max_height = max(int(height_a), int(height_b))

            dst = np.array(
                [
                    [0, 0],
                    [max_width - 1, 0],
                    [max_width - 1, max_height - 1],
                    [0, max_height - 1],
                ],
                dtype="float32",
            )

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(orig, M, (max_width, max_height))
            return warped

    return None
