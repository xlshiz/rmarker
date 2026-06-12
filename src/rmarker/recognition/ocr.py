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
        unenhanced: np.ndarray,
        color_configs: dict,
    ) -> list[tuple[str, str, int]]:
        """Full-page OCR with highlight colour filtering.

        Strategy:
        1. Full-page detection → column boxes.
        2. Crop columns from unenhanced image, resize for fast strip recognition.
        3. Chop each column into fixed-height strips (~80px).
        4. Recognise each strip individually.
        5. Assign colours via background sampling on unenhanced image.
        """
        STRIP_HEIGHT = 80
        STRIP_OVERLAP = 8

        # ── 1. Column detection (on full image for complete coverage) ──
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

        # ── 2–4. Per-column: rotate, chop, recognise ──────────────
        hsv_full = cv2.cvtColor(unenhanced, cv2.COLOR_BGR2HSV)
        results: list[tuple[str, str, int]] = []
        seen: set[str] = set()  # dedup within same page

        for col_pts in col_boxes:
            try:
                col = get_rotate_crop_image(unenhanced, col_pts)
            except Exception:
                continue
            if col is None or col.shape[0] < STRIP_HEIGHT:
                continue

            # Resize column for faster strip recognition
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

                # Pad width to avoid too-narrow strips confusing the rec model
                if strip_w < 20:
                    pad = 20 - strip_w
                    strip = cv2.copyMakeBorder(strip, 0, 0, 0, pad,
                                                cv2.BORDER_CONSTANT, value=(255,255,255))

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

                # Colour sampling (use full column region from unenhanced image)
                # The text recognizer may recognize the full line from a single strip,
                # so we sample the entire column to check for highlight color.
                cx1 = max(0, int(col_pts[:, 0].min()))
                cy1 = max(0, int(col_pts[:, 1].min()))
                cx2 = min(unenhanced.shape[1], int(col_pts[:, 0].max()))
                cy2 = min(unenhanced.shape[0], int(col_pts[:, 1].max()))
                col_region = hsv_full[cy1:cy2, cx1:cx2]
                bg = col_region[
                    (col_region[:, :, 2] > 80) & (col_region[:, :, 1] < 200)
                ]
                best_colour = None
                best_score = 0.0
                if len(bg) > 0:
                    for cname, cfg in color_configs.items():
                        lo = np.array(cfg.hsv_lower)
                        hi = np.array(cfg.hsv_upper)
                        m = (
                            (bg[:, 0] >= lo[0]) & (bg[:, 0] <= hi[0])
                            & (bg[:, 1] >= lo[1]) & (bg[:, 1] <= hi[1])
                        )
                        s = float(np.mean(m))
                        if s > best_score:
                            best_score = s
                            best_colour = cname

                if best_colour and best_score >= self._config.color_match_threshold:
                    results.append((best_colour, text, ly1))

                y += STRIP_HEIGHT - STRIP_OVERLAP

            del col
            gc.collect()

        del hsv_full
        gc.collect()

        return results
