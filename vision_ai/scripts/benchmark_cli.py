"""Standalone benchmarking run: executes a pipeline once and returns its ``BenchmarkReport``."""

from __future__ import annotations

from pathlib import Path

from vision_ai.core.benchmark import BenchmarkReport
from vision_ai.scripts.run_image import run_image


def run_benchmark(image_path: Path, config_root: Path, pipeline_name: str | None = None) -> BenchmarkReport:
    result = run_image(image_path, config_root, pipeline_name=pipeline_name)
    assert result.benchmark is not None, "BenchmarkHook must be wired into the pipeline"
    return result.benchmark  # type: ignore[return-value]
