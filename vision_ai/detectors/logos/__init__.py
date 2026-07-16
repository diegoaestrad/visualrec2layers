from vision_ai.core.registry import default_registry
from vision_ai.detectors.logos.detector import LogoDetector

default_registry.register("logos", lambda config, engine: LogoDetector(config, engine))
