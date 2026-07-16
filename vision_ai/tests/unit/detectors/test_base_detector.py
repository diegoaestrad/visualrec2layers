"""BaseDetector's template method: detect() = preprocess -> infer -> postprocess,
with timing populated and arbitrary exceptions translated to InferenceError.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from vision_ai.core.base_detector import BaseDetector
from vision_ai.core.detection_result import DetectionResult
from vision_ai.core.exceptions import InferenceError


class RecordingDetector(BaseDetector):
    name = "recording"

    def __init__(self):
        self.config = None
        self.inference_engine = None
        self._loaded = False
        self._logger = logging.getLogger("test.recording")
        self.calls: list[str] = []

    def preprocess(self, image, context):
        self.calls.append("preprocess")
        return image

    def infer(self, prepared):
        self.calls.append("infer")
        return prepared

    def postprocess(self, raw, context):
        self.calls.append("postprocess")
        return DetectionResult(source_detector=self.name, boxes=[])


class FailingDetector(RecordingDetector):
    def infer(self, prepared):
        raise ValueError("boom")


class TestDetectTemplateMethod:
    def test_calls_hooks_in_order(self):
        detector = RecordingDetector()
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), context=None)
        assert detector.calls == ["preprocess", "infer", "postprocess"]

    def test_populates_timing_and_source_detector(self):
        detector = RecordingDetector()
        result = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), context=None)
        assert result.timing_ms >= 0.0
        assert result.source_detector == "recording"

    def test_calls_load_lazily_once(self):
        detector = RecordingDetector()
        assert not detector.is_loaded
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), context=None)
        assert detector.is_loaded

    def test_arbitrary_exceptions_are_translated_to_inference_error(self):
        detector = FailingDetector()
        with pytest.raises(InferenceError):
            detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), context=None)
