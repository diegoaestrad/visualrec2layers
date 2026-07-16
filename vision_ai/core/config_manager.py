"""Pydantic configuration schema and loader.

Config passes through Pydantic models, never raw dicts, past the loading
boundary. This gives fail-fast validation (unknown keys, bad enum values,
out-of-range confidence, disabled-detector dependency, etc.) at startup
rather than deep inside a run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from vision_ai.core.exceptions import ConfigValidationError, PipelineConfigurationError


class DeviceConfig(BaseModel):
    preference: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    half_precision: bool = False
    backend: Literal["ultralytics", "onnx", "tensorrt", "torchscript"] = "ultralytics"


class InferenceDefaults(BaseModel):
    confidence: float = Field(0.25, ge=0.0, le=1.0)
    iou: float = Field(0.45, ge=0.0, le=1.0)
    image_size: int = 640
    batch_size: int = Field(1, ge=1)


class TilingConfig(BaseModel):
    enabled: bool = False
    tile_size: int = Field(1024, gt=0)
    overlap: float = Field(0.2, ge=0.0, le=0.9)
    min_image_dim_to_trigger: int = 4000
    global_nms_iou: float = Field(0.5, ge=0.0, le=1.0)
    containment_ratio_threshold: float = Field(0.9, ge=0.0, le=1.0)


class OutputConfig(BaseModel):
    save_images: bool = True
    save_video: bool = False
    save_json: bool = True
    save_csv: bool = False
    save_crops: bool = False
    output_dir: Path = Path("vision_ai/outputs/runs")


class TrackingConfig(BaseModel):
    enabled: bool = False
    backend: Literal["noop", "bytetrack", "deepsort"] = "noop"


class ScopeConfig(BaseModel):
    within: str
    padding: float = Field(0.05, ge=0.0)


class DetectorConfig(BaseModel):
    enabled: bool = True
    weights: str = ""
    inference: InferenceDefaults = InferenceDefaults()
    device: DeviceConfig = DeviceConfig()
    class_filter: list[str] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class PipelineStageConfig(BaseModel):
    name: str
    depends_on: list[str] = Field(default_factory=list)
    scope: Literal["full_image"] | ScopeConfig = "full_image"


class PipelineConfig(BaseModel):
    name: str
    stages: list[PipelineStageConfig]


class AppConfig(BaseModel):
    device: DeviceConfig = DeviceConfig()
    inference: InferenceDefaults = InferenceDefaults()
    tiling: TilingConfig = TilingConfig()
    tracking: TrackingConfig = TrackingConfig()
    output: OutputConfig = OutputConfig()
    detectors: dict[str, DetectorConfig] = Field(default_factory=dict)
    active_pipeline: str | None = None
    pipelines: dict[str, PipelineConfig] = Field(default_factory=dict)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


class ConfigManager:
    """Loads and validates the merged application configuration.

    Merge precedence (lowest to highest): ``default.yaml`` <- profile <-
    detector-specific overrides <- CLI overrides.
    """

    def __init__(self, config_root: Path) -> None:
        self.config_root = config_root
        self._app_config: AppConfig | None = None

    def load(
        self,
        profile: str | None = None,
        pipeline: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> AppConfig:
        merged: dict[str, Any] = _load_yaml(self.config_root / "default.yaml")

        if profile:
            merged = _deep_merge(merged, _load_yaml(self.config_root / "profiles" / f"{profile}.yaml"))

        detectors_dir = self.config_root / "detectors"
        detector_overrides: dict[str, Any] = {}
        if detectors_dir.exists():
            for detector_file in sorted(detectors_dir.glob("*.yaml")):
                detector_overrides[detector_file.stem] = _load_yaml(detector_file)
        merged.setdefault("detectors", {})
        merged["detectors"] = _deep_merge(merged["detectors"], detector_overrides)

        pipelines_dir = self.config_root / "pipelines"
        pipeline_configs: dict[str, Any] = {}
        if pipelines_dir.exists():
            for pipeline_file in sorted(pipelines_dir.glob("*.yaml")):
                data = _load_yaml(pipeline_file)
                pipeline_configs[pipeline_file.stem] = data
        merged.setdefault("pipelines", {})
        merged["pipelines"] = _deep_merge(merged["pipelines"], pipeline_configs)

        if pipeline:
            merged["active_pipeline"] = pipeline

        if overrides:
            merged = _deep_merge(merged, overrides)

        try:
            app_config = AppConfig.model_validate(merged)
        except Exception as exc:  # noqa: BLE001 - translate to a typed platform error
            raise ConfigValidationError(f"invalid configuration: {exc}") from exc

        self._app_config = app_config
        self.validate()
        return app_config

    def validate(self) -> None:
        """Fail fast if any enabled stage depends on / scopes to a disabled detector."""
        if self._app_config is None:
            raise ConfigValidationError("load() must be called before validate()")
        config = self._app_config

        for pipeline_name, pipeline_config in config.pipelines.items():
            stage_names = {s.name for s in pipeline_config.stages}
            for stage in pipeline_config.stages:
                detector_config = config.detectors.get(stage.name)
                stage_enabled = detector_config is None or detector_config.enabled

                referenced: set[str] = set(stage.depends_on)
                if isinstance(stage.scope, ScopeConfig):
                    referenced.add(stage.scope.within)

                for dep_name in referenced:
                    if dep_name not in stage_names:
                        raise PipelineConfigurationError(
                            f"pipeline '{pipeline_name}' stage '{stage.name}' references "
                            f"unknown stage '{dep_name}'"
                        )
                    dep_config = config.detectors.get(dep_name)
                    dep_enabled = dep_config is None or dep_config.enabled
                    if stage_enabled and not dep_enabled:
                        raise PipelineConfigurationError(
                            f"pipeline '{pipeline_name}' stage '{stage.name}' depends on/scopes "
                            f"within disabled detector '{dep_name}'"
                        )

    def get_detector_config(self, name: str) -> DetectorConfig:
        if self._app_config is None:
            raise ConfigValidationError("load() must be called before get_detector_config()")
        return self._app_config.detectors.get(name, DetectorConfig())

    def get_pipeline_config(self, name: str) -> PipelineConfig:
        if self._app_config is None:
            raise ConfigValidationError("load() must be called before get_pipeline_config()")
        if name not in self._app_config.pipelines:
            raise ConfigValidationError(f"no pipeline named '{name}' in config")
        return self._app_config.pipelines[name]
