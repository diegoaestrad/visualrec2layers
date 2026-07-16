"""ONNXRuntime backend.

Scaffolded for the architecture but not yet validated end-to-end on any
platform in this phase — raises a clear error rather than silently
pretending to work. Implement alongside ``scripts/export_model.py``
producing real ``.onnx`` artifacts before relying on this in production.
"""

from __future__ import annotations

from typing import Any

import torch

from vision_ai.core.exceptions import DeviceUnsupportedError
from vision_ai.core.model_registry import ModelHandle


class ONNXBackend:
    """Wraps ``onnxruntime.InferenceSession``. Not yet implemented — see module docstring."""

    def load(self, handle: ModelHandle, device: torch.device, half_precision: bool) -> None:
        raise DeviceUnsupportedError(
            "ONNXBackend is scaffolded but not yet validated — implement session creation "
            "with the correct ExecutionProvider (CUDAExecutionProvider / CoreMLExecutionProvider "
            "for Apple Silicon / CPUExecutionProvider) before use."
        )

    def infer(self, prepared_input: Any) -> Any:
        raise DeviceUnsupportedError("ONNXBackend.infer() not yet implemented")

    def warmup(self, input_shape: tuple[int, ...]) -> None:
        raise DeviceUnsupportedError("ONNXBackend.warmup() not yet implemented")

    def close(self) -> None:
        pass
