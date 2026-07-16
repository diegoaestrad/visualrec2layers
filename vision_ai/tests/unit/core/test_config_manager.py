"""ConfigManager: merge precedence and fail-fast validation of stage dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vision_ai.core.config_manager import ConfigManager
from vision_ai.core.exceptions import PipelineConfigurationError


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture
def config_root(tmp_path: Path) -> Path:
    root = tmp_path / "config"
    _write_yaml(root / "default.yaml", {"active_pipeline": "demo"})
    return root


class TestConfigMerging:
    def test_detector_yaml_overrides_are_merged_into_app_config(self, config_root: Path):
        _write_yaml(config_root / "detectors" / "person.yaml", {"enabled": True, "class_filter": ["person"]})
        manager = ConfigManager(config_root)
        app_config = manager.load()
        assert app_config.detectors["person"].enabled is True
        assert app_config.detectors["person"].class_filter == ["person"]

    def test_pipeline_yaml_files_are_collected_by_stem(self, config_root: Path):
        _write_yaml(
            config_root / "pipelines" / "demo.yaml",
            {"name": "demo", "stages": [{"name": "person", "depends_on": [], "scope": "full_image"}]},
        )
        manager = ConfigManager(config_root)
        app_config = manager.load()
        assert "demo" in app_config.pipelines
        assert app_config.pipelines["demo"].stages[0].name == "person"


class TestFailFastValidation:
    def test_enabled_stage_scoped_within_disabled_detector_raises(self, config_root: Path):
        _write_yaml(config_root / "detectors" / "person.yaml", {"enabled": True})
        _write_yaml(config_root / "detectors" / "face.yaml", {"enabled": True})  # face itself enabled...
        _write_yaml(
            config_root / "pipelines" / "demo.yaml",
            {
                "name": "demo",
                "stages": [
                    {"name": "person", "depends_on": [], "scope": "full_image"},
                    {"name": "face", "depends_on": ["person"], "scope": {"within": "vehicle", "padding": 0.1}},
                    # ...but scoped within 'vehicle', which is never declared/enabled
                ],
            },
        )
        manager = ConfigManager(config_root)
        with pytest.raises(PipelineConfigurationError):
            manager.load()

    def test_disabled_stage_depending_on_disabled_detector_does_not_raise(self, config_root: Path):
        _write_yaml(config_root / "detectors" / "vehicle.yaml", {"enabled": False})
        _write_yaml(config_root / "detectors" / "license_plate.yaml", {"enabled": False})
        _write_yaml(
            config_root / "pipelines" / "demo.yaml",
            {
                "name": "demo",
                "stages": [
                    {"name": "vehicle", "depends_on": [], "scope": "full_image"},
                    {"name": "license_plate", "depends_on": ["vehicle"], "scope": {"within": "vehicle", "padding": 0.05}},
                ],
            },
        )
        manager = ConfigManager(config_root)
        app_config = manager.load()  # must not raise
        assert app_config.detectors["license_plate"].enabled is False
