from vision_ai.core.registry import default_registry
from vision_ai.detectors.animals.detector import AnimalDetector

default_registry.register("animals", lambda config, engine: AnimalDetector(config, engine))
