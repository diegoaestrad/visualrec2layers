"""Pipeline orchestration.

``Pipeline`` runs a config-driven, topologically-ordered chain of detector
stages. It never contains capability-specific logic (no
``if stage == "face": crop_to_person_boxes(...)``) — stage ordering comes
from ``depends_on``, and scoping (e.g. "face runs inside person boxes")
comes from a ``ScopeStrategy`` resolved per stage. Cross-cutting concerns
(benchmarking, export, logging) attach via ``PipelineHook``s (Observer
pattern) so detectors and the pipeline itself stay free of I/O/metrics code.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

from vision_ai.core.base_detector import BaseDetector
from vision_ai.core.detection_result import BoundingBox, DetectionResult
from vision_ai.core.exceptions import PipelineConfigurationError
from vision_ai.core.logger import get_logger
from vision_ai.core.tiling import TilingDecorator

if TYPE_CHECKING:
    from vision_ai.core.config_manager import AppConfig, PipelineConfig, ScopeConfig
    from vision_ai.core.inference_engine import InferenceEngine
    from vision_ai.core.registry import DetectorRegistry

_logger = get_logger("vision_ai.core.pipeline")


@dataclass(slots=True)
class PipelineContext:
    """Shared, mutable state threaded through a single pipeline run."""

    image: np.ndarray
    image_shape: tuple[int, int]
    run_id: str
    source_metadata: dict = field(default_factory=dict)
    results: dict[str, DetectionResult] = field(default_factory=dict)


@dataclass(slots=True)
class PipelineResult:
    run_id: str
    image_shape: tuple[int, int]
    results: dict[str, DetectionResult]
    source_metadata: dict = field(default_factory=dict)
    benchmark: object | None = None  # populated by BenchmarkHook; typed as object to avoid a core->benchmark cycle


class ScopeStrategy(Protocol):
    """Resolves the regions a stage's detector should run within."""

    def get_regions(self, context: PipelineContext) -> list[BoundingBox] | None:
        """Return regions to crop-and-detect within, or ``None`` to run on the full image."""
        ...


class FullImageScope:
    def get_regions(self, context: PipelineContext) -> list[BoundingBox] | None:
        return None


class RunWithinBoxesOf:
    """Runs the detector once per box produced by an upstream detector, padded by a fraction."""

    def __init__(self, source_detector: str, padding: float = 0.0) -> None:
        self.source_detector = source_detector
        self.padding = padding

    def get_regions(self, context: PipelineContext) -> list[BoundingBox] | None:
        upstream = context.results.get(self.source_detector)
        if upstream is None:
            return []
        image_h, image_w = context.image_shape
        padded: list[BoundingBox] = []
        for box in upstream.boxes:
            pad_x = (box.x2 - box.x1) * self.padding
            pad_y = (box.y2 - box.y1) * self.padding
            padded.append(
                BoundingBox(
                    x1=box.x1 - pad_x, y1=box.y1 - pad_y,
                    x2=box.x2 + pad_x, y2=box.y2 + pad_y,
                    class_id=box.class_id, class_name=box.class_name,
                    confidence=box.confidence,
                ).clip(image_w, image_h)
            )
        return padded


@dataclass(slots=True)
class PipelineStage:
    detector: BaseDetector
    depends_on: list[str] = field(default_factory=list)
    scope: ScopeStrategy = field(default_factory=FullImageScope)
    enabled: bool = True

    @property
    def name(self) -> str:
        return self.detector.name

    def should_run(self, context: PipelineContext) -> bool:
        return self.enabled

    def execute(self, context: PipelineContext) -> DetectionResult:
        regions = self.scope.get_regions(context)
        if regions is None:
            return self.detector.detect(context.image, context)

        merged = DetectionResult(source_detector=self.detector.name)
        for region in regions:
            x1, y1, x2, y2 = (int(v) for v in (region.x1, region.y1, region.x2, region.y2))
            crop = context.image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_result = self.detector.detect(crop, context)
            merged = merged.merge(crop_result.translate(x1, y1))
        return merged


class PipelineHook(Protocol):
    def before_run(self, context: PipelineContext) -> None: ...
    def after_run(self, context: PipelineContext, result: PipelineResult) -> None: ...
    def before_stage(self, stage: PipelineStage, context: PipelineContext) -> None: ...
    def after_stage(self, stage: PipelineStage, result: DetectionResult, context: PipelineContext) -> None: ...


def _topological_order(stages: list[PipelineStage]) -> list[PipelineStage]:
    by_name = {s.name: s for s in stages}
    in_degree = {s.name: 0 for s in stages}
    dependents: dict[str, list[str]] = {s.name: [] for s in stages}

    for stage in stages:
        for dep in stage.depends_on:
            if dep not in by_name:
                raise PipelineConfigurationError(
                    f"stage '{stage.name}' depends on unknown stage '{dep}'"
                )
            dependents[dep].append(stage.name)
            in_degree[stage.name] += 1

    queue = [name for name, deg in in_degree.items() if deg == 0]
    ordered: list[str] = []
    while queue:
        name = queue.pop(0)
        ordered.append(name)
        for child in dependents[name]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(ordered) != len(stages):
        raise PipelineConfigurationError("pipeline stage graph contains a cycle")

    return [by_name[name] for name in ordered]


class Pipeline:
    """Runs a topologically-ordered, config-driven chain of detector stages."""

    def __init__(
        self,
        stages: list[PipelineStage],
        hooks: list[PipelineHook] | None = None,
        tiling_config=None,
    ) -> None:
        self.stages = _topological_order(stages)
        self.hooks = hooks or []
        self.tiling_config = tiling_config

    def run(self, image: np.ndarray, run_id: str | None = None, source_metadata: dict | None = None) -> PipelineResult:
        run_id = run_id or str(uuid.uuid4())
        image_h, image_w = image.shape[:2]
        context = PipelineContext(
            image=image, image_shape=(image_h, image_w),
            run_id=run_id, source_metadata=source_metadata or {},
        )

        for hook in self.hooks:
            hook.before_run(context)

        for stage in self.stages:
            if not stage.should_run(context):
                continue
            active_stage = self._maybe_wrap_for_tiling(stage, image_w, image_h)
            for hook in self.hooks:
                hook.before_stage(active_stage, context)
            result = active_stage.execute(context)
            context.results[stage.name] = result
            for hook in self.hooks:
                hook.after_stage(active_stage, result, context)

        pipeline_result = PipelineResult(
            run_id=run_id, image_shape=(image_h, image_w),
            results=context.results, source_metadata=context.source_metadata,
        )
        for hook in self.hooks:
            hook.after_run(context, pipeline_result)
        return pipeline_result

    def _maybe_wrap_for_tiling(self, stage: PipelineStage, image_w: int, image_h: int) -> PipelineStage:
        """Wrap full-image-scope stages with ``TilingDecorator`` when the image is huge.

        Scoped stages (e.g. face-within-person) already operate on
        detector-cropped sub-regions and are left untouched — tiling exists
        to solve whole-frame scanning of 50-200MP images, not small crops.
        """
        if self.tiling_config is None or not self.tiling_config.enabled:
            return stage
        if not isinstance(stage.scope, FullImageScope):
            return stage
        if max(image_w, image_h) < self.tiling_config.min_image_dim_to_trigger:
            return stage
        if isinstance(stage.detector, TilingDecorator):
            return stage
        wrapped_detector = TilingDecorator(stage.detector, self.tiling_config)
        return PipelineStage(
            detector=wrapped_detector, depends_on=stage.depends_on,
            scope=stage.scope, enabled=stage.enabled,
        )


def build_scope(scope_config: "ScopeConfig | str") -> ScopeStrategy:
    from vision_ai.core.config_manager import ScopeConfig as _ScopeConfig

    if isinstance(scope_config, _ScopeConfig):
        return RunWithinBoxesOf(scope_config.within, scope_config.padding)
    return FullImageScope()


def build_pipeline(
    pipeline_config: "PipelineConfig",
    app_config: "AppConfig",
    registry: "DetectorRegistry",
    inference_engine: "InferenceEngine",
    hooks: list[PipelineHook] | None = None,
) -> Pipeline:
    """Assemble a ``Pipeline`` from validated config, the detector registry, and a shared engine."""
    stages: list[PipelineStage] = []
    for stage_config in pipeline_config.stages:
        detector_config = app_config.detectors.get(stage_config.name)
        if detector_config is not None and not detector_config.enabled:
            continue
        detector = registry.create(stage_config.name, detector_config, inference_engine)
        stages.append(
            PipelineStage(
                detector=detector,
                depends_on=[d for d in stage_config.depends_on if _stage_enabled(app_config, d)],
                scope=build_scope(stage_config.scope),
            )
        )
    return Pipeline(stages, hooks=hooks, tiling_config=app_config.tiling)


def _stage_enabled(app_config: "AppConfig", name: str) -> bool:
    detector_config = app_config.detectors.get(name)
    return detector_config is None or detector_config.enabled
