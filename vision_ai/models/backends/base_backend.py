"""The backend contract every inference engine adapter implements."""

from __future__ import annotations

from typing import Any, Protocol

import torch

from vision_ai.core.model_registry import ModelHandle


class ModelBackend(Protocol):
    """Adapter around a specific inference runtime (Ultralytics, ONNXRuntime, TensorRT, ...)."""

    def load(self, handle: ModelHandle, device: torch.device, half_precision: bool) -> None: ...

    def infer(self, prepared_input: Any) -> Any: ...

    def warmup(self, input_shape: tuple[int, ...]) -> None: ...

    def close(self) -> None: ...

    @property
    def class_names(self) -> dict[int, str]:
        """Model's class-id -> class-name mapping, available after ``load()``."""
        ...
