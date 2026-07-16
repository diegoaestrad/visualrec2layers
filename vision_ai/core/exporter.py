"""Result export: annotated images, JSON, CSV, crops.

Each writer is a small, independent class implementing ``ExportWriter``.
Adding a new export format means adding one writer class and one config
flag — never touching ``ResultExporter`` itself. Attaches to the pipeline
via ``ExportHook`` (a ``PipelineHook``), so detectors never perform I/O.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from vision_ai.core.logger import get_logger
from vision_ai.core.pipeline import PipelineContext, PipelineResult
from vision_ai.utils.drawing import draw_boxes
from vision_ai.utils.image_io import write_image

if TYPE_CHECKING:
    from vision_ai.core.config_manager import OutputConfig

_logger = get_logger("vision_ai.core.exporter")


class ExportWriter(Protocol):
    def write(self, pipeline_result: PipelineResult, image, output_dir: Path) -> Path | None: ...


class AnnotatedImageWriter:
    def write(self, pipeline_result: PipelineResult, image, output_dir: Path) -> Path | None:
        all_boxes = [box for result in pipeline_result.results.values() for box in result.boxes]
        annotated = draw_boxes(image, all_boxes)
        path = output_dir / "annotated" / f"{pipeline_result.run_id}.jpg"
        write_image(path, annotated)
        return path


class JSONResultWriter:
    def write(self, pipeline_result: PipelineResult, image, output_dir: Path) -> Path | None:
        path = output_dir / "results.json"
        payload = {
            "run_id": pipeline_result.run_id,
            "image_shape": pipeline_result.image_shape,
            "source_metadata": pipeline_result.source_metadata,
            "results": {name: r.to_dict() for name, r in pipeline_result.results.items()},
            "benchmark": pipeline_result.benchmark.to_dict() if pipeline_result.benchmark else None,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


class CSVResultWriter:
    def write(self, pipeline_result: PipelineResult, image, output_dir: Path) -> Path | None:
        path = output_dir / "results.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["detector", "class_name", "confidence", "x1", "y1", "x2", "y2"])
            for name, result in pipeline_result.results.items():
                for box in result.boxes:
                    writer.writerow([name, box.class_name, box.confidence, box.x1, box.y1, box.x2, box.y2])
        return path


class CropWriter:
    def write(self, pipeline_result: PipelineResult, image, output_dir: Path) -> Path | None:
        crop_dir = output_dir / "crops"
        for name, result in pipeline_result.results.items():
            for index, box in enumerate(result.boxes):
                x1, y1, x2, y2 = (int(v) for v in (box.x1, box.y1, box.x2, box.y2))
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                write_image(crop_dir / f"{name}_{index}.jpg", crop)
        return crop_dir


class ResultExporter:
    def __init__(self, writers: list[ExportWriter]) -> None:
        self.writers = writers

    def export(self, pipeline_result: PipelineResult, image, output_dir: Path) -> dict[str, Path | None]:
        output_dir = output_dir / pipeline_result.run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path | None] = {}
        for writer in self.writers:
            written[type(writer).__name__] = writer.write(pipeline_result, image, output_dir)
        _logger.info("exported run '%s' to %s", pipeline_result.run_id, output_dir)
        return written


def build_exporter(output_config: "OutputConfig") -> ResultExporter:
    writers: list[ExportWriter] = []
    if output_config.save_images:
        writers.append(AnnotatedImageWriter())
    if output_config.save_json:
        writers.append(JSONResultWriter())
    if output_config.save_csv:
        writers.append(CSVResultWriter())
    if output_config.save_crops:
        writers.append(CropWriter())
    return ResultExporter(writers)


class ExportHook:
    """A ``PipelineHook`` that delegates to ``ResultExporter`` on run completion."""

    def __init__(self, exporter: ResultExporter, output_dir: Path) -> None:
        self.exporter = exporter
        self.output_dir = output_dir

    def before_run(self, context: PipelineContext) -> None:
        pass

    def before_stage(self, stage, context: PipelineContext) -> None:
        pass

    def after_stage(self, stage, result, context: PipelineContext) -> None:
        pass

    def after_run(self, context: PipelineContext, result: PipelineResult) -> None:
        self.exporter.export(result, context.image, self.output_dir)
