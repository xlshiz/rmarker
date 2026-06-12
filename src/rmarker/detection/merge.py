"""Merge nearby or overlapping highlight bounding boxes.

When morphological operations over-segment a highlighted line into
multiple boxes, this module reunites them using a union-find clustering
based on spatial proximity.
"""

from __future__ import annotations


Box = tuple[int, int, int, int]  # (x, y, width, height)


def _iou(a: Box, b: Box) -> float:
    """Calculate Intersection over Union of two (x, y, w, h) boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter = (x2 - x1) * (y2 - y1)
    area_a = a[2] * a[3]
    area_b = b[2] * b[3]
    return inter / (area_a + area_b - inter)


def _should_merge(
    a: Box,
    b: Box,
    h_gap: int = 10,
    v_gap: int = 5,
) -> bool:
    """Return True if two boxes are close enough to be merged."""
    if _iou(a, b) > 0:
        return True  # Overlapping

    x1, y1, w1, h1 = a
    x2, y2, w2, h2 = b

    # Vertically on the same line?
    vertical_overlap = (
        abs(y1 - y2) < v_gap
        or (y1 <= y2 <= y1 + h1 + v_gap)
        or (y2 <= y1 <= y2 + h2 + v_gap)
    )

    # Horizontal gap between boxes
    h_dist = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
    # Vertical gap
    v_dist = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))

    return vertical_overlap and h_dist < h_gap and v_dist < v_gap * 3


def _union_box(boxes: list[Box]) -> Box:
    """Compute the smallest bounding box that encloses all given boxes."""
    x_min = min(b[0] for b in boxes)
    y_min = min(b[1] for b in boxes)
    x_max = max(b[0] + b[2] for b in boxes)
    y_max = max(b[1] + b[3] for b in boxes)
    return (x_min, y_min, x_max - x_min, y_max - y_min)


def merge_regions(
    regions: list[tuple[str, int, int, int, int]],
    h_gap: int = 10,
    v_gap: int = 5,
) -> list[tuple[str, int, int, int, int]]:
    """Merge nearby/overlapping highlight regions, grouped by color.

    Uses union-find to cluster boxes of the same color that are spatially
    adjacent, then outputs one bounding box per cluster.

    Args:
        regions: List of (color, x, y, w, h) tuples.
        h_gap: Maximum horizontal gap in pixels for merging.
        v_gap: Maximum vertical gap in pixels for merging.

    Returns:
        Merged list of (color, x, y, w, h) region tuples.
    """
    # Group by color
    by_color: dict[str, list[Box]] = {}
    for color, x, y, w, h in regions:
        by_color.setdefault(color, []).append((x, y, w, h))

    merged: list[tuple[str, int, int, int, int]] = []

    for color, boxes in by_color.items():
        if not boxes:
            continue

        n = len(boxes)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        for i in range(n):
            for j in range(i + 1, n):
                if _should_merge(boxes[i], boxes[j], h_gap, v_gap):
                    union(i, j)

        # Collect clusters
        clusters: dict[int, list[Box]] = {}
        for i in range(n):
            clusters.setdefault(find(i), []).append(boxes[i])

        for cluster_boxes in clusters.values():
            merged.append((color, *_union_box(cluster_boxes)))

    return merged
