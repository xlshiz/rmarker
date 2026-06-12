"""Smoke tests for rmarker core modules."""

from rmarker.config import AppConfig, ColorConfig, load_config


def test_default_config_has_colors():
    config = load_config()
    assert "yellow" in config.colors
    assert "pink" in config.colors
    assert "green" in config.colors
    assert "blue" in config.colors


def test_default_preprocessing_settings():
    config = load_config()
    assert config.preprocessing.deskew is True
    assert config.preprocessing.auto_orient is True


def test_yellow_color_config():
    config = load_config()
    yellow = config.colors["yellow"]
    assert yellow.markdown_style == "bold"
    assert yellow.hsv_lower == (22, 50, 100)
    assert yellow.hsv_upper == (38, 255, 255)


def test_apply_cli_color_filter():
    from rmarker.config import apply_cli_overrides

    config = load_config()
    config = apply_cli_overrides(config, {"colors": ["yellow", "blue"]})
    assert set(config.colors.keys()) == {"yellow", "blue"}


def test_apply_cli_deskew_override():
    from rmarker.config import apply_cli_overrides

    config = load_config()
    config = apply_cli_overrides(config, {"deskew": False})
    assert config.preprocessing.deskew is False
