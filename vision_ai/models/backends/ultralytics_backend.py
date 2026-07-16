"""Ultralytics YOLO backend. Fully working on CPU and MPS; CUDA path shares the same code."""

from __future__ import annotations

from typing import Any

import torch
from ultralytics import YOLO

from vision_ai.core.exceptions import InferenceError, ModelLoadError
from vision_ai.core.logger import get_logger
from vision_ai.core.model_registry import ModelHandle

_logger = get_logger("vision_ai.models.backends.ultralytics")


class UltralyticsBackend:
    """Wraps ``ultralytics.YOLO``, keeping all ``.to(device)``/``.half()`` calls here."""

    def __init__(self) -> None:
        self._model: YOLO | None = None
        self._device: torch.device | None = None
        self._half: bool = False

    def load(self, handle: ModelHandle, device: torch.device, half_precision: bool) -> None:
        try:
            self._model = YOLO(str(handle.path))
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"failed to load Ultralytics weights from {handle.path}: {exc}") from exc
        self._device = device
        self._half = half_precision
        _logger.info(
            "loaded '%s' (variant=%s) on device=%s half=%s",
            handle.detector_name, handle.variant_name, device, half_precision,
        )

    def infer(self, prepared_input: Any) -> Any:
        if self._model is None:
            raise InferenceError("UltralyticsBackend.infer() called before load()")
        image, params = prepared_input
        try:
            results = self._model.predict(
                source=image,
                device=self._device,
                quantize=16 if self._half else None,
                conf=params.get("confidence", 0.25),
                iou=params.get("iou", 0.45),
                imgsz=params.get("image_size", 640),
                classes=params.get("class_ids"),
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Ultralytics forward pass failed: {exc}") from exc
        return results[0]

    def warmup(self, input_shape: tuple[int, ...]) -> None:
        if self._model is None:
            return
        import numpy as np

        dummy = np.zeros(input_shape, dtype=np.uint8)
        self.infer((dummy, {}))

    def close(self) -> None:
        self._model = None

    @property
    def class_names(self) -> dict[int, str]:
        if self._model is None:
            return {}
        return dict(self._model.names)
