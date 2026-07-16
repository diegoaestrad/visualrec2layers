"""Structured exception hierarchy for the platform.

Every layer should catch narrow, framework-specific exceptions and re-raise
with context rather than letting raw torch/cv2/onnxruntime errors leak to
callers. This is what makes Rich-based logging produce clear, actionable
messages instead of stack-trace soup.
"""

from __future__ import annotations


class VisionAIError(Exception):
    """Base class for all platform errors."""


class ConfigValidationError(VisionAIError):
    """Raised when a loaded configuration fails schema or cross-field validation."""


class DetectorNotRegisteredError(VisionAIError):
    """Raised when a pipeline stage references a detector name not in the registry."""


class ModelLoadError(VisionAIError):
    """Raised when a model backend fails to load weights."""


class WeightIntegrityError(VisionAIError):
    """Raised when a weight file's checksum does not match its manifest entry."""


class InferenceError(VisionAIError):
    """Raised when a forward pass fails at the backend level."""


class DeviceUnsupportedError(VisionAIError):
    """Raised when a requested device/precision/backend combination is not available."""


class FrameSourceError(VisionAIError):
    """Raised when a frame source (video file, RTSP stream, webcam) fails to yield frames."""


class PipelineConfigurationError(VisionAIError):
    """Raised when a pipeline's stage graph is invalid (missing dependency, cycle, disabled scope target)."""
