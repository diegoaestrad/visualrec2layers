from vision_ai.core.registry import default_registry
from vision_ai.detectors.custom_object.detector import CustomObjectDetector

default_registry.register("custom_object", lambda config, engine: CustomObjectDetector(config, engine))
