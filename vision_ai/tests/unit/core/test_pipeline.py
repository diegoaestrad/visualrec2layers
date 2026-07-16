"""Pipeline stage ordering and scoping — the mechanism that expresses
"face runs inside person boxes" as config, not code.

Uses a mock detector (no real model/GPU) so this runs in milliseconds.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from vision_ai.core.base_detector import BaseDetector
from vision_ai.core.detection_result import BoundingBox, DetectionResult
from vision_ai.core.exceptions import PipelineConfigurationError
from vision_ai.core.pipeline import FullImageScope, Pipeline, PipelineStage, RunWithinBoxesOf


class MockDetector(BaseDetector):
    """Returns a single fixed-size box covering the whole input it's given."""

    def __init__(self, name: str, class_name: str = "object") -> None:
        self.name = name
        self.config = None
        self.inference_engine = None
        self._loaded = True
        self._class_name = class_name
        self._logger = logging.getLogger(f"test.{name}")

    def preprocess(self, image, context):
        return image

    def infer(self, prepared):
        return prepared

    def postprocess(self, raw, context) -> DetectionResult:
        h, w = raw.shape[:2]
        box = BoundingBox(x1=0, y1=0, x2=w, y2=h, class_id=0, class_name=self._class_name, confidence=0.9)
        return DetectionResult(source_detector=self.name, boxes=[box])


def _blank_image(h=100, w=100):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestTopologicalOrdering:
    def test_independent_stages_preserve_declaration_order(self):
        stages = [
            PipelineStage(detector=MockDetector("a")),
            PipelineStage(detector=MockDetector("b")),
        ]
        pipeline = Pipeline(stages)
        assert [s.name for s in pipeline.stages] == ["a", "b"]

    def test_dependency_forces_upstream_before_downstream_regardless_of_declaration_order(self):
        stages = [
            PipelineStage(detector=MockDetector("face"), depends_on=["person"]),
            PipelineStage(detector=MockDetector("person")),
        ]
        pipeline = Pipeline(stages)
        names = [s.name for s in pipeline.stages]
        assert names.index("person") < names.index("face")

    def test_cycle_raises(self):
        stages = [
            PipelineStage(detector=MockDetector("a"), depends_on=["b"]),
            PipelineStage(detector=MockDetector("b"), depends_on=["a"]),
        ]
        with pytest.raises(PipelineConfigurationError):
            Pipeline(stages)

    def test_unknown_dependency_raises(self):
        stages = [PipelineStage(detector=MockDetector("a"), depends_on=["missing"])]
        with pytest.raises(PipelineConfigurationError):
            Pipeline(stages)


class TestScoping:
    def test_full_image_scope_runs_detector_on_whole_frame(self):
        stages = [PipelineStage(detector=MockDetector("person"), scope=FullImageScope())]
        pipeline = Pipeline(stages)
        result = pipeline.run(_blank_image(h=100, w=200))
        box = result.results["person"].boxes[0]
        assert (box.x1, box.y1, box.x2, box.y2) == (0, 0, 200, 100)

    def test_scoped_stage_runs_within_upstream_boxes_and_remaps_coordinates(self):
        stages = [
            PipelineStage(detector=MockDetector("person"), scope=FullImageScope()),
            PipelineStage(
                detector=MockDetector("face", class_name="face"),
                depends_on=["person"],
                scope=RunWithinBoxesOf("person", padding=0.0),
            ),
        ]
        pipeline = Pipeline(stages)
        image = _blank_image(h=100, w=100)
        result = pipeline.run(image)

        person_box = result.results["person"].boxes[0]
        assert (person_box.x1, person_box.y1, person_box.x2, person_box.y2) == (0, 0, 100, 100)

        # face detector ran on the full person crop (which is the whole image here),
        # and its box must be remapped back into full-image coordinates.
        face_box = result.results["face"].boxes[0]
        assert (face_box.x1, face_box.y1, face_box.x2, face_box.y2) == (0, 0, 100, 100)

    def test_scoped_stage_with_no_upstream_detections_produces_empty_result(self):
        class EmptyDetector(MockDetector):
            def postprocess(self, raw, context):
                return DetectionResult(source_detector=self.name, boxes=[])

        stages = [
            PipelineStage(detector=EmptyDetector("person"), scope=FullImageScope()),
            PipelineStage(
                detector=MockDetector("face", class_name="face"),
                depends_on=["person"],
                scope=RunWithinBoxesOf("person"),
            ),
        ]
        pipeline = Pipeline(stages)
        result = pipeline.run(_blank_image())
        assert result.results["face"].boxes == []
