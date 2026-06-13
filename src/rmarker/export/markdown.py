"""Markdown export for recognized highlighted text.

Generates a structured Markdown file with page-by-page organization
and optional page number references.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from rmarker.config import AppConfig
from rmarker.recognition.postprocess import HighlightedLine


def export_to_markdown(
    lines: list[HighlightedLine],
    config: AppConfig,
    source_files: list[str],
    output_path: Path,
) -> None:
    """Generate and write a Markdown file from highlighted text lines.

    Args:
        lines: Recognized and post-processed text lines.
        config: Application configuration.
        source_files: Original image file names (for page references).
        output_path: Destination path for the Markdown file.
    """
    pages: dict[int, list[HighlightedLine]] = {}
    for line in lines:
        pages.setdefault(line.page_index, []).append(line)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# 标注摘录\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"源文件: {', '.join(source_files)}\n\n")

        for page_idx in sorted(pages.keys()):
            page_lines = pages[page_idx]
            src_name = (
                source_files[page_idx]
                if page_idx < len(source_files)
                else f"page_{page_idx}"
            )

            f.write(f"{config.export.page_separator}\n\n")

            if config.export.include_page_numbers:
                page_ref = config.export.page_number_format.format(page=src_name)
                f.write(f"{page_ref}\n\n")

            for line in page_lines:
                f.write(f"{line.text}\n\n")
