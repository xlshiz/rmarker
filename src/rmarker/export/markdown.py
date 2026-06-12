"""Markdown export for recognized highlighted text.

Generates a structured Markdown file with page-by-page organization,
color-coded formatting, and optional page number references.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from rmarker.config import AppConfig
from rmarker.recognition.postprocess import HighlightedLine

# Mapping from config markdown_style to transform function
STYLE_FORMATTERS: dict[str, str] = {
    "bold": "**",
    "italic": "*",
    "code": "`",
    "quote": "> ",
    "none": "",
}


def _format_line(text: str, style: str) -> str:
    """Apply markdown formatting to a text line based on style name.

    Supported styles: bold (**text**), italic (*text*), code (`text`),
    quote (> text), none (plain text).
    """
    if not style or style == "none":
        return text

    if style == "quote":
        return f"> {text}"

    delimiter = STYLE_FORMATTERS.get(style, "")
    if delimiter:
        return f"{delimiter}{text}{delimiter}"

    return text


def export_to_markdown(
    lines: list[HighlightedLine],
    config: AppConfig,
    source_files: list[str],
    output_path: Path,
) -> None:
    """Generate and write a Markdown file from highlighted text lines.

    The output is organized by page. Within each page, lines appear
    in vertical (top-to-bottom) reading order, each formatted according
    to its highlight color's `markdown_style` setting.

    Args:
        lines: Recognized and post-processed text lines.
        config: Application configuration (drives formatting).
        source_files: Original image file names (for page references).
        output_path: Destination path for the Markdown file.
    """
    # Group lines by page
    pages: dict[int, list[HighlightedLine]] = {}
    for line in lines:
        pages.setdefault(line.page_index, []).append(line)

    # Build a lookup from color name → markdown_style for fast access
    style_of = {name: c.markdown_style for name, c in config.colors.items()}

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

            # Lines already sorted by y_position from postprocess.sort_by_position
            for line in page_lines:
                style = style_of.get(line.color, "none")
                formatted = _format_line(line.text, style)
                f.write(f"{formatted}\n\n")
