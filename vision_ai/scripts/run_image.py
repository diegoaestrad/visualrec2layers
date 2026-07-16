"""Run a named pipeline against a single image. Thin wrapper around ``AnalysisService``."""

from __future__ import annotations

from pathlib import Path

from vision_ai.core.pipeline import PipelineResult
from vision_ai.services.analysis_service import AnalysisService
from vision_ai.utils.image_io import read_image


def run_image(
    image_path: Path,
    config_root: Path,
    pipeline_name: str | None = None,
    profile: str | None = None,
) -> PipelineResult:
    service = AnalysisService(config_root, profile=profile)
    image = read_image(image_path)
    return service.analyze_image(image, pipeline_name=pipeline_name)
