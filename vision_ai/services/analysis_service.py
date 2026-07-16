"""The core use case: run a named pipeline against a single image and export results.

Both ``api/`` and ``scripts/`` delegate to this class so business logic
isn't duplicated between the HTTP and CLI entry points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import vision_ai.detectors  # noqa: F401 - import triggers self-registration of every detector plugin
from vision_ai.core.benchmark import BenchmarkHook
from vision_ai.core.config_manager import ConfigManager
from vision_ai.core.exporter import ExportHook, build_exporter
from vision_ai.core.inference_engine import InferenceEngine
from vision_ai.core.logger import PipelineLoggingHook, get_logger
from vision_ai.core.pipeline import Pipeline, PipelineResult, build_pipeline
from vision_ai.core.registry import default_registry

_logger = get_logger("vision_ai.services.analysis")


class AnalysisService:
    """Wires ``ConfigManager`` -> ``DetectorRegistry`` -> ``Pipeline`` -> hooks."""

    def __init__(self, config_root: Path, profile: str | None = None) -> None:
        self.config_manager = ConfigManager(config_root)
        self.app_config = self.config_manager.load(profile=profile)
        self.inference_engine = InferenceEngine()
        self.registry = default_registry

    def build_pipeline(self, pipeline_name: str | None = None) -> Pipeline:
        pipeline_name = pipeline_name or self.app_config.active_pipeline
        if pipeline_name is None:
            raise ValueError("no pipeline specified and no active_pipeline set in config")
        pipeline_config = self.config_manager.get_pipeline_config(pipeline_name)

        hooks = [
            PipelineLoggingHook(),
            BenchmarkHook(device_preference=self.app_config.device.preference),
            ExportHook(build_exporter(self.app_config.output), Path(self.app_config.output.output_dir)),
        ]
        return build_pipeline(pipeline_config, self.app_config, self.registry, self.inference_engine, hooks=hooks)

    def analyze_image(
        self, image: np.ndarray, pipeline_name: str | None = None, run_id: str | None = None
    ) -> PipelineResult:
        pipeline = self.build_pipeline(pipeline_name)
        return pipeline.run(image, run_id=run_id)
