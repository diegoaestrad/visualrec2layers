"""Load and validate the merged configuration without running any inference."""

from __future__ import annotations

from pathlib import Path

from vision_ai.core.config_manager import AppConfig, ConfigManager


def validate_config(config_root: Path, profile: str | None = None) -> AppConfig:
    manager = ConfigManager(config_root)
    return manager.load(profile=profile)
