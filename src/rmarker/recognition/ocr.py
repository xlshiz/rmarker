"""PaddleOCR wrapper for Chinese/English text recognition.

Provides a lightweight adapter around PaddleOCR that supports lazy
initialization, per-region cropping, and full-page OCR with region filtering.
"""

from __future__ import annotations

import gc

import cv2
import numpy as np
from paddleocr import PaddleOCR
from paddleocr.tools.infer.utility import get_rotate_crop_image

from rmarker.config import OcrConfig

COL_MAX_WIDTH = 500


class OcrEngine:
    """Lazy-initialized wrapper around PaddleOCR."""

    def __init__(self, config: OcrConfig) -> None:
        self._config = config
        self._ocr: PaddleOCR | None = None

    @property
    def ocr(self) -> PaddleOCR:
        if self._ocr is None:
            kwargs: dict = {
                "lang": self._config.lang,
                "text_det_thresh": self._config.det_db_thresh,
                "text_det_box_thresh": self._config.det_db_box_thresh,
            }
            if hasattr(PaddleOCR.__init__, "__code__"):
                kwargs["use_textline_orientation"] = self._config.use_angle_cls
            self._ocr = PaddleOCR(**kwargs)
        return self._ocr

    def recognize_full_page(
        self,
        image: np.ndarray,
    ) -> list[tuple[str, int]]:
        """Full-page OCR returning all detected text.

        Args:
            image: Enhanced BGR image for OCR.

        Returns:
            List of (text, y_position) tuples.
        """
        STRIP_HEIGHT = 80
        STRIP_OVERLAP = 8

        old_drop = self.ocr.drop_score
        try:
            self.ocr.drop_score = 0.0
            pipe = self.ocr.ocr(image)
        except Exception:
            return []
        finally:
            self.ocr.drop_score = old_drop

        if pipe is None or pipe[0] is None:
            return []

        col_boxes: list[np.ndarray] = []
        for item in pipe[0]:
            pts = np.array(item[0], dtype=np.float32)
            if pts.shape == (4, 2):
                col_boxes.append(pts)
        del pipe
        gc.collect()

        if not col_boxes:
            return []

        results: list[tuple[str, int]] = []
        seen: set[str] = set()

        for col_pts in col_boxes:
            try:
                col = get_rotate_crop_image(image, col_pts)
            except Exception:
                continue
            if col is None or col.shape[0] < STRIP_HEIGHT:
                continue

            col_h, col_w = col.shape[:2]
            if col_w > COL_MAX_WIDTH:
                col_scale = COL_MAX_WIDTH / col_w
                col = cv2.resize(col, (COL_MAX_WIDTH, int(col_h * col_scale)),
                                 interpolation=cv2.INTER_AREA)

            h, w = col.shape[:2]
            y = 0
            while y < h:
                y2 = min(y + STRIP_HEIGHT, h)
                strip = col[y:y2, :]
                strip_h, strip_w = strip.shape[:2]

                if strip_w < 20:
                    pad = 20 - strip_w
                    strip = cv2.copyMakeBorder(strip, 0, 0, 0, pad,
                                                cv2.BORDER_CONSTANT, value=(255, 255, 255))

                try:
                    out = self.ocr.text_recognizer([strip])
                except Exception:
                    y += STRIP_HEIGHT - STRIP_OVERLAP
                    continue

                if not out or not out[0] or not out[0]:
                    y += STRIP_HEIGHT - STRIP_OVERLAP
                    continue

                text, conf = out[0][0]
                text = (text or "").strip()
                if not text or conf < 0.25 or text in seen:
                    y += STRIP_HEIGHT - STRIP_OVERLAP
                    continue
                seen.add(text)

                ly1 = int(col_pts[:, 1].min()) + y
                results.append((text, ly1))

                y += STRIP_HEIGHT - STRIP_OVERLAP

            del col
            gc.collect()

        return results
