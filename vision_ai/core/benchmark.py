"""Automatic benchmarking: time per stage, GPU/RAM usage, FPS, object counts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from vision_ai.core.detection_result import DetectionResult
from vision_ai.core.device_manager import DeviceManager
from vision_ai.core.pipeline import PipelineContext, PipelineResult, PipelineStage


@dataclass(slots=True)
class BenchmarkReport:
    per_stage_ms: dict[str, float] = field(default_factory=dict)
    total_ms: float = 0.0
    fps: float = 0.0
    gpu_memory_mb: float | None = None
    ram_mb: float | None = None
    object_counts: dict[str, int] = field(default_factory=dict)
    avg_confidence: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "per_stage_ms": self.per_stage_ms,
            "total_ms": self.total_ms,
            "fps": self.fps,
            "gpu_memory_mb": self.gpu_memory_mb,
            "ram_mb": self.ram_mb,
            "object_counts": self.object_counts,
            "avg_confidence": self.avg_confidence,
        }


class BenchmarkHook:
    """A ``PipelineHook`` that records timing/memory/count metrics without touching detector code."""

    def __init__(self, device_manager: DeviceManager | None = None, device_preference: str = "auto") -> None:
        self.device_manager = device_manager or DeviceManager()
        self.device_preference = device_preference
        self._run_start: float = 0.0
        self._per_stage_ms: dict[str, float] = {}

    def before_run(self, context: PipelineContext) -> None:
        self._run_start = time.perf_counter()
        self._per_stage_ms = {}

    def before_stage(self, stage: PipelineStage, context: PipelineContext) -> None:
        pass

    def after_stage(self, stage: PipelineStage, result: DetectionResult, context: PipelineContext) -> None:
        self._per_stage_ms[stage.name] = result.timing_ms

    def after_run(self, context: PipelineContext, result: PipelineResult) -> None:
        total_ms = (time.perf_counter() - self._run_start) * 1000.0
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0

        object_counts: dict[str, int] = {}
        confidence_sums: dict[str, float] = {}
        for detection_result in result.results.values():
            for box in detection_result.boxes:
                object_counts[box.class_name] = object_counts.get(box.class_name, 0) + 1
                confidence_sums[box.class_name] = confidence_sums.get(box.class_name, 0.0) + box.confidence
        avg_confidence = {
            class_name: confidence_sums[class_name] / object_counts[class_name]
            for class_name in object_counts
        }

        device = self.device_manager.resolve_device(self.device_preference)  # type: ignore[arg-type]
        memory = self.device_manager.memory_stats(device)

        result.benchmark = BenchmarkReport(
            per_stage_ms=dict(self._per_stage_ms),
            total_ms=total_ms,
            fps=fps,
            gpu_memory_mb=memory.allocated_mb,
            ram_mb=None,
            object_counts=object_counts,
            avg_confidence=avg_confidence,
        )
