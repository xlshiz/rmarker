"""Text post-processing: deduplication, ordering, and cleanup."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class HighlightedLine:
    """A single line of recognized highlighted text."""

    text: str
    page_index: int
    color: str
    y_position: int  # vertical pixel coordinate on page
    confidence: float = 1.0


def deduplicate_lines(lines: list[HighlightedLine]) -> list[HighlightedLine]:
    """Remove exact duplicate lines (same text content)."""
    seen: set[str] = set()
    result: list[HighlightedLine] = []
    for line in lines:
        normalized = line.text.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(line)
    return result


def sort_by_position(lines: list[HighlightedLine]) -> list[HighlightedLine]:
    """Sort lines by page index, then by vertical position (top to bottom)."""
    return sorted(lines, key=lambda ln: (ln.page_index, ln.y_position))


def clean_text(text: str) -> str:
    """Basic text cleanup: collapse whitespace, remove edge artifacts."""
    # Collapse all whitespace to single spaces
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned
