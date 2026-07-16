"""Shared base for every YOLO-backed detector (Person/Face/Vehicle/Plate/Logo/Animal/TrafficSign/CustomObject).

These are all genuinely "is-a YOLODetector" — same tensor contract, same
letterbox-free Ultralytics preprocessing, same NMS postprocessing; only the
weights file and class filter differ, so inheritance (not composition) is
the right amount of shared code here. ``OCRDetector`` is deliberately a
parallel, non-YOLO branch off ``BaseDetector`` instead (see
``detectors/ocr/detector.py``) since it has a fundamentally different
tensor contract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from vision_ai.core.base_detector import BaseDetector
from vision_ai.core.detection_result import BoundingBox, DetectionResult
from vision_ai.core.model_registry import ModelRegistry, get_default_registry

if TYPE_CHECKING:
    from vision_ai.core.config_manager import DetectorConfig
    from vision_ai.core.inference_engine import InferenceEngine
    from vision_ai.core.pipeline import PipelineContext


class YOLODetector(BaseDetector):
    """Concrete base for anything backed by an Ultralytics/ONNX/TensorRT YOLO model."""

    def __init__(
        self,
        config: "DetectorConfig",
        inference_engine: "InferenceEngine",
        model_registry: ModelRegistry | None = None,
    ) -> None:
        super().__init__(config, inference_engine)
        self.model_registry = model_registry or get_default_registry()
        self._backend = None
        self._class_ids: list[int] | None = None
        self._class_ids_resolved = False

    def _do_load(self) -> None:
        precision = "fp16" if self.config.device.half_precision else "fp32"
        handle = self.model_registry.resolve(
            self.name, backend=self.config.device.backend, precision=precision
        )
        self.model_registry.verify_integrity(handle)
        self._backend = self.inference_engine.get_backend(
            handle, self.config.device.preference, self.config.device.half_precision
        )

    def _resolve_class_ids(self) -> list[int] | None:
        if self._class_ids_resolved:
            return self._class_ids
        self._class_ids_resolved = True
        if self.config.class_filter is None:
            self._class_ids = None
            return None
        names = self._backend.class_names if self._backend is not None else {}
        name_to_id = {name: class_id for class_id, name in names.items()}
        ids = [name_to_id[name] for name in self.config.class_filter if name in name_to_id]
        self._class_ids = ids or None
        return self._class_ids

    def preprocess(self, image: np.ndarray, context: "PipelineContext") -> Any:
        params = {
            "confidence": self.config.inference.confidence,
            "iou": self.config.inference.iou,
            "image_size": self.config.inference.image_size,
            "class_ids": self._resolve_class_ids(),
        }
        return image, params

    def infer(self, prepared: Any) -> Any:
        return self.inference_engine.run(self._backend, prepared)

    def postprocess(self, raw: Any, context: "PipelineContext") -> DetectionResult:
        boxes: list[BoundingBox] = []
        if raw.boxes is not None:
            names = raw.names
            for detection in raw.boxes:
                x1, y1, x2, y2 = (float(v) for v in detection.xyxy[0].tolist())
                class_id = int(detection.cls[0])
                confidence = float(detection.conf[0])
                boxes.append(
                    BoundingBox(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        class_id=class_id, class_name=names.get(class_id, str(class_id)),
                        confidence=confidence,
                    )
                )
        return DetectionResult(source_detector=self.name, boxes=boxes)
