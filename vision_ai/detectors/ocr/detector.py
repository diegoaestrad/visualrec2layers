"""OCR text detection/recognition — wraps PaddleOCR, not yet implemented.

Deliberately a parallel, non-YOLO branch off ``BaseDetector`` (not
``YOLODetector``): OCR engines have a fundamentally different inference API
(text recognition, not box regression), so ``BaseDetector`` is the only
thing this shares with the YOLO-backed detectors. Intended to run scoped
``within: license_plate`` per config/pipelines/full_surveillance.yaml.

# TODO: implement — wrap ``paddleocr.PaddleOCR`` (see the ``ocr`` extra in
# pyproject.toml) in preprocess (crop/deskew/binarize) and infer/postprocess
# (engine.ocr(crop) -> text + confidence, wrapped as DetectionResult with
# metadata={"text": ..., "text_confidence": ...}).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vision_ai.core.base_detector import BaseDetector
from vision_ai.core.detection_result import DetectionResult
from vision_ai.core.pipeline import PipelineContext


class OCRDetector(BaseDetector):
    name = "ocr"

    def preprocess(self, image: np.ndarray, context: PipelineContext) -> Any:
        raise NotImplementedError("OCRDetector is scaffolded — wrap PaddleOCR before use")

    def infer(self, prepared: Any) -> Any:
        raise NotImplementedError("OCRDetector is scaffolded — wrap PaddleOCR before use")

    def postprocess(self, raw: Any, context: PipelineContext) -> DetectionResult:
        raise NotImplementedError("OCRDetector is scaffolded — wrap PaddleOCR before use")
