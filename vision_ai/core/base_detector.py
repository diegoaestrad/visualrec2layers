"""The core detector contract.

``BaseDetector`` is a Template Method ABC: ``detect()`` wires
preprocess -> infer -> postprocess consistently for every detector, with
timing and error translation applied uniformly. Subclasses only implement
the three abstract hooks — they never touch device/precision logic (that
lives behind ``InferenceEngine``) or I/O/metrics (that lives behind
``PipelineHook``s).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from vision_ai.core.detection_result import DetectionResult
from vision_ai.core.exceptions import InferenceError
from vision_ai.core.logger import get_logger

if TYPE_CHECKING:
    from vision_ai.core.config_manager import DetectorConfig
    from vision_ai.core.inference_engine import InferenceEngine
    from vision_ai.core.pipeline import PipelineContext

PreparedInput = Any
RawOutput = Any


class BaseDetector(ABC):
    """Abstract base for every detection capability in the platform."""

    #: unique registry key, e.g. "person", "face" — set by subclasses
    name: str = "unnamed"

    def __init__(self, config: "DetectorConfig", inference_engine: "InferenceEngine") -> None:
        self.config = config
        self.inference_engine = inference_engine
        self._loaded = False
        self._logger = get_logger(f"vision_ai.detectors.{self.name}")

    # -- lifecycle -----------------------------------------------------

    def load(self) -> None:
        """Resolve and warm up the underlying model backend. Idempotent."""
        if self._loaded:
            return
        self._do_load()
        self._loaded = True

    def warmup(self) -> None:
        """Run a dummy forward pass to pay JIT/allocation cost outside the request path."""

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def close(self) -> None:
        self._loaded = False

    def _do_load(self) -> None:
        """Backend-specific load logic. Default no-op; override if needed."""

    # -- template method -------------------------------------------------

    def detect(self, image: np.ndarray, context: "PipelineContext") -> DetectionResult:
        """Run preprocess -> infer -> postprocess, with timing and error translation."""
        if not self._loaded:
            self.load()
        start = time.perf_counter()
        try:
            prepared = self.preprocess(image, context)
            raw = self.infer(prepared)
            result = self.postprocess(raw, context)
        except InferenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate to a typed platform error
            raise InferenceError(f"detector '{self.name}' failed: {exc}") from exc
        result.timing_ms = (time.perf_counter() - start) * 1000.0
        result.source_detector = self.name
        return result

    # -- hooks subclasses implement ----------------------------------------

    @abstractmethod
    def preprocess(self, image: np.ndarray, context: "PipelineContext") -> PreparedInput:
        """Transform the input image/crop into whatever ``infer`` expects."""

    @abstractmethod
    def infer(self, prepared: PreparedInput) -> RawOutput:
        """Run the forward pass via ``self.inference_engine``. No device logic here."""

    @abstractmethod
    def postprocess(self, raw: RawOutput, context: "PipelineContext") -> DetectionResult:
        """Decode the raw model output into a ``DetectionResult``."""
