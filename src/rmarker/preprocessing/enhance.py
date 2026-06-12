"""Image enhancement: denoising and contrast improvement for OCR."""

import cv2
import numpy as np


def denoise(image: np.ndarray) -> np.ndarray:
    """Apply mild denoising to reduce camera sensor noise.

    Uses Non-local Means Denoising which preserves edges better
    than Gaussian blur — important for text readability.

    Args:
        image: BGR image as numpy array.

    Returns:
        Denoised BGR image.
    """
    return cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)


def _apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to a single-channel image."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def enhance_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE contrast enhancement for better OCR accuracy.

    Converts to grayscale, applies CLAHE, and converts back to BGR.
    This loses color information — use enhance_color() to preserve colors.

    Args:
        image: BGR image as numpy array.
        clip_limit: Threshold for contrast limiting (higher = more contrast).
        tile_grid: Grid size for local equalization (smaller = more local).

    Returns:
        Contrast-enhanced BGR image (grayscale-like, 3 identical channels).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced_gray = _apply_clahe(gray, clip_limit, tile_grid)
    return cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)


def enhance_color(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE contrast enhancement while preserving color.

    Uses LAB color space: CLAHE is applied only to the L (lightness)
    channel, leaving the a and b (color) channels untouched.
    This improves text/background contrast without distorting colors,
    making it suitable for both highlight detection and OCR.

    Args:
        image: BGR image as numpy array.
        clip_limit: Threshold for contrast limiting (higher = more contrast).
        tile_grid: Grid size for local equalization (smaller = more local).

    Returns:
        Contrast-enhanced BGR image with preserved color.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_enhanced = _apply_clahe(l, clip_limit, tile_grid)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
