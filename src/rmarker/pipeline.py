"""Main processing pipeline: orchestrates all stages from image to Markdown."""

from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import track

from rmarker.config import AppConfig
from rmarker.detection.highlight import detect_highlights, draw_highlight_regions
from rmarker.detection.merge import merge_regions
from rmarker.export.markdown import export_to_markdown
from rmarker.preprocessing.deskew import deskew
from rmarker.preprocessing.enhance import denoise, enhance_contrast, enhance_color
from rmarker.preprocessing.orient import auto_orient
from rmarker.recognition.ocr import OcrEngine
from rmarker.recognition.postprocess import (
    HighlightedLine,
    clean_text,
    deduplicate_lines,
    sort_by_position,
)

console = Console()


def _load_image(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path))
    if image is None:
        console.print(f"[yellow]⚠[/yellow] 无法读取图片: {path}")
    return image


def process_images(
    image_paths: list[Path],
    config: AppConfig,
    output_path: Path,
    preview_dir: Path | None = None,
) -> None:
    """Run the full pipeline on a list of image files.

    Pipeline stages:
      1. Load & denoise
      2. Auto-orient (rotation correction)
      3. Perspective deskew (flatten page)
      4. Contrast enhancement
      5. Highlight color detection
      6. Region merging
      7. OCR text recognition
      8. Post-processing (dedup, sort)
      9. Markdown export

    Args:
        image_paths: Ordered list of image file paths.
        config: Full application configuration.
        output_path: Destination for the output Markdown file.
        preview_dir: If set, save annotated preview images here.
    """
    ocr: OcrEngine | None = None
    all_lines: list[HighlightedLine] = []
    source_files = [p.name for p in image_paths]

    iterable: list[Path] | track = image_paths
    if config.advanced.progress_bar:
        iterable = track(image_paths, description="处理页面...")

    for page_idx, img_path in enumerate(iterable):
        image = _load_image(img_path)
        if image is None:
            continue

        raw_for_color = image.copy()

        if config.preprocessing.denoise:
            image = denoise(image)

        if config.preprocessing.auto_orient:
            image = auto_orient(image)
            raw_for_color = image.copy()

        if config.preprocessing.deskew:
            deskewed = deskew(image)
            if deskewed is not None:
                image = deskewed

        enhanced = enhance_color(
            image,
            clip_limit=config.preprocessing.clahe_clip_limit,
            tile_grid=config.preprocessing.clahe_tile_grid,
        )

        regions = detect_highlights(
            raw_for_color,
            config.colors,
            min_area_ratio=config.detection.min_area_ratio,
        )

        if not regions:
            console.print(f"  [dim]→ {img_path.name}: 未检测到标注区域[/dim]")
            del image, raw_for_color, enhanced
            gc.collect()
            continue

        regions = merge_regions(
            regions,
            h_gap=config.detection.merge_horizontal_gap,
            v_gap=config.detection.merge_vertical_gap,
        )

        console.print(
            f"  [dim]→ {img_path.name}: 检测到 {len(regions)} 个标注区域[/dim]"
        )

        if preview_dir:
            preview = draw_highlight_regions(raw_for_color, regions)
            preview_path = preview_dir / f"preview_{img_path.stem}.jpg"
            cv2.imwrite(str(preview_path), preview)
            del preview

        if ocr is None:
            ocr = OcrEngine(config.ocr)

        page_results = ocr.recognize_full_page(enhanced)
        for text, y_pos in page_results:
            cleaned = clean_text(text)
            if cleaned:
                all_lines.append(
                    HighlightedLine(
                        text=cleaned,
                        page_index=page_idx,
                        y_position=y_pos,
                    )
                )

        del image, raw_for_color, enhanced, regions
        gc.collect()

    if not all_lines:
        console.print("[yellow]⚠[/yellow] 未识别到任何标注文字")
        return

    all_lines = deduplicate_lines(all_lines)
    all_lines = sort_by_position(all_lines)

    export_to_markdown(all_lines, config, source_files, output_path)
    console.print(
        f"[green]✓[/green] 共提取 {len(all_lines)} 条标注，已保存到: {output_path}"
    )
