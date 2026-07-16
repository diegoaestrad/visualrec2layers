"""Backend-agnostic inference execution.

Detectors call ``inference_engine.run(...)`` and never see ``torch.device``,
``.to(device)``, ``.half()``, or an ONNXRuntime session directly. This is
the concrete mechanism behind the device-agnostic requirement.
"""

from __future__ import annotations

from typing import Any

from vision_ai.core.device_manager import DeviceManager
from vision_ai.core.exceptions import DeviceUnsupportedError
from vision_ai.core.logger import get_logger
from vision_ai.core.model_registry import ModelHandle
from vision_ai.models.backends.base_backend import ModelBackend

_logger = get_logger("vision_ai.core.inference_engine")

_BACKEND_FACTORIES: dict[str, Any] = {}


def _backend_factory(backend_name: str):
    """Lazily import backend classes so e.g. ONNXRuntime isn't required just to run YOLO."""
    if backend_name in _BACKEND_FACTORIES:
        return _BACKEND_FACTORIES[backend_name]
    if backend_name == "ultralytics":
        from vision_ai.models.backends.ultralytics_backend import UltralyticsBackend
        factory = UltralyticsBackend
    elif backend_name == "onnx":
        from vision_ai.models.backends.onnx_backend import ONNXBackend
        factory = ONNXBackend
    elif backend_name == "tensorrt":
        from vision_ai.models.backends.tensorrt_backend import TensorRTBackend
        factory = TensorRTBackend
    else:
        raise DeviceUnsupportedError(f"unknown backend '{backend_name}'")
    _BACKEND_FACTORIES[backend_name] = factory
    return factory


class InferenceEngine:
    """Resolves and caches ``ModelBackend`` instances per (model, device, precision)."""

    def __init__(self, device_manager: DeviceManager | None = None) -> None:
        self.device_manager = device_manager or DeviceManager()
        self._cache: dict[tuple[str, str, str, bool], ModelBackend] = {}

    def get_backend(
        self,
        handle: ModelHandle,
        device_preference: str = "auto",
        requested_half: bool = False,
    ) -> ModelBackend:
        device = self.device_manager.resolve_device(device_preference)  # type: ignore[arg-type]
        half = self.device_manager.resolve_precision(device, requested_half)
        cache_key = (handle.detector_name, handle.variant_name, str(device), half)

        if cache_key in self._cache:
            return self._cache[cache_key]

        factory = _backend_factory(handle.backend)
        backend = factory()
        backend.load(handle, device, half)
        self._cache[cache_key] = backend
        _logger.info("resolved backend '%s' for '%s' on %s", handle.backend, handle.detector_name, device)
        return backend

    def run(self, backend: ModelBackend, prepared_input: Any) -> Any:
        return backend.infer(prepared_input)

    def evict(self, handle: ModelHandle) -> None:
        """Unload cached backends for a model (LRU/memory-pressure eviction hook)."""
        keys_to_drop = [k for k in self._cache if k[0] == handle.detector_name]
        for key in keys_to_drop:
            self._cache[key].close()
            del self._cache[key]
