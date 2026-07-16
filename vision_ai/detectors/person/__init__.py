from vision_ai.core.registry import default_registry
from vision_ai.detectors.person.detector import PersonDetector

default_registry.register("person", lambda config, engine: PersonDetector(config, engine))
