"""Device resolution and capability probing.

Detectors and model backends never call ``torch.device``, ``.to(device)``,
``.half()``, or ``torch.cuda.is_available()`` directly — all of that is
centralized here so device logic never leaks into detector code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from vision_ai.core.exceptions import DeviceUnsupportedError
from vision_ai.core.logger import get_logger

DevicePreference = Literal["auto", "cuda", "mps", "cpu"]

_logger = get_logger("vision_ai.core.device_manager")


@dataclass(frozen=True, slots=True)
class DeviceCapabilities:
    device_type: str
    supports_fp16: bool
    supports_tensorrt: bool
    supports_onnx_acceleration: bool


@dataclass(frozen=True, slots=True)
class MemoryStats:
    device_type: str
    allocated_mb: float | None
    reserved_mb: float | None


class DeviceManager:
    """Resolves an abstract device preference to a concrete ``torch.device``.

    Resolution order for ``"auto"``: CUDA -> MPS -> CPU. Apple Silicon (MPS)
    does not implement the full CUDA op set — some ops silently fall back to
    CPU or error depending on the torch version, so fp16 is *not* assumed
    safe on MPS even when the caller asks for it; ``capabilities()`` reports
    this explicitly so callers can force fp32 with a clear warning instead
    of crashing.
    """

    def resolve_device(self, preference: DevicePreference = "auto") -> torch.device:
        if preference == "cuda":
            if not torch.cuda.is_available():
                raise DeviceUnsupportedError("CUDA requested but not available on this machine")
            return torch.device("cuda")
        if preference == "mps":
            if not torch.backends.mps.is_available():
                raise DeviceUnsupportedError("MPS requested but not available on this machine")
            return torch.device("mps")
        if preference == "cpu":
            return torch.device("cpu")

        # auto
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def capabilities(self, device: torch.device) -> DeviceCapabilities:
        if device.type == "cuda":
            return DeviceCapabilities(
                device_type="cuda", supports_fp16=True,
                supports_tensorrt=True, supports_onnx_acceleration=True,
            )
        if device.type == "mps":
            # fp16 on MPS is inconsistent across torch/op versions; treat as
            # unsupported by default so InferenceEngine forces fp32 rather
            # than risking a silent CPU fallback or a hard crash mid-run.
            return DeviceCapabilities(
                device_type="mps", supports_fp16=False,
                supports_tensorrt=False, supports_onnx_acceleration=False,
            )
        return DeviceCapabilities(
            device_type="cpu", supports_fp16=False,
            supports_tensorrt=False, supports_onnx_acceleration=False,
        )

    def resolve_precision(self, device: torch.device, requested_half: bool) -> bool:
        """Return the actual half-precision flag to use, downgrading with a warning if unsafe."""
        caps = self.capabilities(device)
        if requested_half and not caps.supports_fp16:
            _logger.warning(
                "fp16 requested but not safely supported on device '%s' — forcing fp32", device.type
            )
            return False
        return requested_half

    def memory_stats(self, device: torch.device) -> MemoryStats:
        if device.type == "cuda":
            return MemoryStats(
                device_type="cuda",
                allocated_mb=torch.cuda.memory_allocated(device) / (1024 * 1024),
                reserved_mb=torch.cuda.memory_reserved(device) / (1024 * 1024),
            )
        # torch does not expose allocator stats for MPS/CPU as of this version
        return MemoryStats(device_type=device.type, allocated_mb=None, reserved_mb=None)
