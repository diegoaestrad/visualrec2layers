"""TensorRT backend.

Scaffolded but not yet validated. TensorRT ``.engine`` files are
GPU-architecture- and driver/TensorRT-version-specific — an engine built on
one machine cannot simply be copied to another. ``ModelRegistry`` should
eventually record the exact GPU arch/driver/TensorRT version an engine was
built for so a mismatched engine is rejected with a clear error instead of
a cryptic TensorRT runtime crash.
"""

from __future__ import annotations

from typing import Any

import torch

from vision_ai.core.exceptions import DeviceUnsupportedError
from vision_ai.core.model_registry import ModelHandle


class TensorRTBackend:
    """Wraps a TensorRT execution context. Not yet implemented — see module docstring."""

    def load(self, handle: ModelHandle, device: torch.device, half_precision: bool) -> None:
        if device.type != "cuda":
            raise DeviceUnsupportedError("TensorRT requires a CUDA device")
        raise DeviceUnsupportedError(
            "TensorRTBackend is scaffolded but not yet validated — implement engine "
            "loading and execution context management before use."
        )

    def infer(self, prepared_input: Any) -> Any:
        raise DeviceUnsupportedError("TensorRTBackend.infer() not yet implemented")

    def warmup(self, input_shape: tuple[int, ...]) -> None:
        raise DeviceUnsupportedError("TensorRTBackend.warmup() not yet implemented")

    def close(self) -> None:
        pass
