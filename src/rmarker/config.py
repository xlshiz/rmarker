"""Configuration loading and merging for rmarker.

Loads TOML configuration with sensible defaults and supports CLI overrides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib


@dataclass
class PreprocessingConfig:
    denoise: bool = False
    deskew: bool = True
    auto_orient: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)


@dataclass
class ColorConfig:
    label: str = ""
    hsv_lower: tuple[int, int, int] = (0, 0, 0)
    hsv_upper: tuple[int, int, int] = (255, 255, 255)
    markdown_style: str = "bold"
    priority: int = 1


@dataclass
class DetectionConfig:
    merge_horizontal_gap: int = 10
    merge_vertical_gap: int = 5
    min_area_ratio: float = 0.0001


@dataclass
class OcrConfig:
    lang: str = "ch"
    use_angle_cls: bool = True
    det_db_thresh: float = 0.3
    det_db_box_thresh: float = 0.5
    color_match_threshold: float = 0.08


@dataclass
class ExportConfig:
    page_separator: str = "---"
    include_page_numbers: bool = True
    page_number_format: str = "**[p.{page}]**"


@dataclass
class AdvancedConfig:
    save_intermediate: bool = False
    progress_bar: bool = True


@dataclass
class AppConfig:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    colors: dict[str, ColorConfig] = field(default_factory=dict)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    advanced: AdvancedConfig = field(default_factory=AdvancedConfig)


DEFAULT_COLORS: dict[str, ColorConfig] = {
    "yellow": ColorConfig(
        label="黄色标注",
        hsv_lower=(22, 50, 100),
        hsv_upper=(38, 255, 255),
        markdown_style="bold",
        priority=1,
    ),
    "pink": ColorConfig(
        label="粉色标注",
        hsv_lower=(150, 30, 100),
        hsv_upper=(175, 255, 255),
        markdown_style="italic",
        priority=2,
    ),
    "green": ColorConfig(
        label="绿色标注（荧光黄绿）",
        hsv_lower=(35, 30, 80),
        hsv_upper=(85, 255, 255),
        markdown_style="code",
        priority=3,
    ),
    "blue": ColorConfig(
        label="蓝色标注",
        hsv_lower=(100, 40, 80),
        hsv_upper=(130, 255, 255),
        markdown_style="quote",
        priority=4,
    ),
}


def _parse_color_section(data: dict[str, Any]) -> ColorConfig:
    return ColorConfig(
        label=data.get("label", ""),
        hsv_lower=tuple(data["hsv_lower"]),
        hsv_upper=tuple(data["hsv_upper"]),
        markdown_style=data.get("markdown_style", "bold"),
        priority=data.get("priority", 1),
    )


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from TOML file, falling back to built-in defaults.

    If config_path is None, looks for ``rmarker.toml`` in the current
    working directory as a convenience.
    """
    config = AppConfig(colors=DEFAULT_COLORS.copy())

    if config_path is None:
        auto_path = Path("rmarker.toml")
        if auto_path.exists():
            config_path = auto_path

    if config_path is None or not config_path.exists():
        return config

    with open(config_path, "rb") as f:
        data = tomllib.load(f)

    if "preprocessing" in data:
        pp = data["preprocessing"]
        config.preprocessing = PreprocessingConfig(
            denoise=pp.get("denoise", False),
            deskew=pp.get("deskew", True),
            auto_orient=pp.get("auto_orient", True),
            clahe_clip_limit=pp.get("clahe_clip_limit", 2.0),
            clahe_tile_grid=tuple(pp.get("clahe_tile_grid", [8, 8])),
        )

    if "colors" in data:
        for name, color_data in data["colors"].items():
            config.colors[name] = _parse_color_section(color_data)

    if "detection" in data:
        det = data["detection"]
        config.detection = DetectionConfig(
            merge_horizontal_gap=det.get("merge_horizontal_gap", 10),
            merge_vertical_gap=det.get("merge_vertical_gap", 5),
            min_area_ratio=det.get("min_area_ratio", 0.0001),
        )

    if "ocr" in data:
        ocr = data["ocr"]
        config.ocr = OcrConfig(
            lang=ocr.get("lang", "ch"),
            use_angle_cls=ocr.get("use_angle_cls", True),
            det_db_thresh=ocr.get("det_db_thresh", 0.3),
            det_db_box_thresh=ocr.get("det_db_box_thresh", 0.5),
            color_match_threshold=ocr.get("color_match_threshold", 0.25),
        )

    if "export" in data:
        exp = data["export"]
        config.export = ExportConfig(
            page_separator=exp.get("page_separator", "---"),
            include_page_numbers=exp.get("include_page_numbers", True),
            page_number_format=exp.get("page_number_format", "**[p.{page}]**"),
        )

    if "advanced" in data:
        adv = data["advanced"]
        config.advanced = AdvancedConfig(
            save_intermediate=adv.get("save_intermediate", False),
            progress_bar=adv.get("progress_bar", True),
        )

    return config


def apply_cli_overrides(config: AppConfig, overrides: dict[str, Any]) -> AppConfig:
    """Apply CLI-specified overrides to the config in-place."""
    if "colors" in overrides and overrides["colors"]:
        enabled = set(overrides["colors"])
        config.colors = {k: v for k, v in config.colors.items() if k in enabled}

    if "deskew" in overrides and overrides["deskew"] is not None:
        config.preprocessing.deskew = overrides["deskew"]

    if "auto_orient" in overrides and overrides["auto_orient"] is not None:
        config.preprocessing.auto_orient = overrides["auto_orient"]

    return config
