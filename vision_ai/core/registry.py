"""Plugin registration for detectors.

Each ``detectors/<name>/__init__.py`` self-registers on import. Adding a
new detector means dropping a new package under ``detectors/`` plus one
line of config — never editing ``Pipeline`` or any central switchboard.
This is the Open/Closed Principle applied to the detector set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from vision_ai.core.exceptions import DetectorNotRegisteredError

if TYPE_CHECKING:
    from vision_ai.core.base_detector import BaseDetector
    from vision_ai.core.config_manager import DetectorConfig
    from vision_ai.core.inference_engine import InferenceEngine

DetectorFactory = Callable[["DetectorConfig", "InferenceEngine"], "BaseDetector"]


class DetectorRegistry:
    """A name -> factory mapping for detector classes."""

    def __init__(self) -> None:
        self._factories: dict[str, DetectorFactory] = {}

    def register(self, name: str, factory: DetectorFactory) -> None:
        self._factories[name] = factory

    def create(self, name: str, config: "DetectorConfig", engine: "InferenceEngine") -> "BaseDetector":
        if name not in self._factories:
            raise DetectorNotRegisteredError(
                f"no detector registered under name '{name}'. "
                f"Registered: {sorted(self._factories)}"
            )
        return self._factories[name](config, engine)

    def list_registered(self) -> list[str]:
        return sorted(self._factories)

    def is_registered(self, name: str) -> bool:
        return name in self._factories


#: process-wide default registry — detector packages register themselves here on import
default_registry = DetectorRegistry()
