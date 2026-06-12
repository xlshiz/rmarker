"""CLI entry point for rmarker — the highlighter extraction tool."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from rmarker.config import apply_cli_overrides, load_config
from rmarker.pipeline import process_images

app = typer.Typer(
    name="rmarker",
    help="从书页照片中提取荧光笔标注的文字，导出为 Markdown 文件。",
    no_args_is_help=True,
)

console = Console()


@app.command()
def process(
    images: list[Path] = typer.Argument(
        ...,
        help="一张或多张书页照片（JPEG / PNG）。",
        exists=True,
    ),
    output: Path = typer.Option(
        Path("highlights.md"),
        "--output",
        "-o",
        help="输出的 Markdown 文件路径。",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="TOML 配置文件路径（可选）。",
        exists=True,
    ),
    colors: Optional[list[str]] = typer.Option(
        None,
        "--colors",
        help="仅检测指定颜色的标注，如: --colors yellow pink",
    ),
    no_deskew: bool = typer.Option(
        False,
        "--no-deskew",
        help="关闭透视校正。",
    ),
    no_orient: bool = typer.Option(
        False,
        "--no-orient",
        help="关闭自动方向检测。",
    ),
    preview: bool = typer.Option(
        False,
        "--preview",
        help="保存带标注框的预览图，便于调试验证。",
    ),
    preview_dir: Optional[Path] = typer.Option(
        None,
        "--preview-dir",
        help="预览图存放目录（默认: ./previews）。",
    ),
) -> None:
    """处理书页照片，提取荧光笔标注的文字。

    示例：
        rmarker process page1.jpg page2.jpg -o notes.md
        rmarker process *.jpg --colors yellow pink --preview
        rmarker process scan.jpg -c my_config.toml
    """
    # Load configuration (with built-in defaults if no file provided)
    app_config = load_config(config)

    # Apply CLI overrides
    overrides: dict = {}
    if colors:
        overrides["colors"] = colors
    if no_deskew:
        overrides["deskew"] = False
    if no_orient:
        overrides["auto_orient"] = False
    app_config = apply_cli_overrides(app_config, overrides)

    # Set up preview directory
    preview_path: Path | None = None
    if preview:
        preview_path = preview_dir or Path("./previews")
        preview_path.mkdir(exist_ok=True)

    console.print(f"[bold]rmarker[/bold] — 处理 {len(images)} 张图片...")

    process_images(
        image_paths=images,
        config=app_config,
        output_path=output,
        preview_dir=preview_path,
    )


@app.command()
def validate(
    config_path: Path = typer.Argument(
        ...,
        help="待验证的 TOML 配置文件路径。",
        exists=True,
    ),
) -> None:
    """验证 TOML 配置文件是否正确。"""
    try:
        cfg = load_config(config_path)
        console.print(f"[green]✓[/green] 配置文件有效: {config_path}")
        console.print(f"  已配置颜色: {', '.join(cfg.colors.keys())}")
        console.print(f"  透视校正: {'开启' if cfg.preprocessing.deskew else '关闭'}")
        console.print(f"  自动方向: {'开启' if cfg.preprocessing.auto_orient else '关闭'}")
    except Exception as e:
        console.print(f"[red]✗[/red] 配置文件无效: {e}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
