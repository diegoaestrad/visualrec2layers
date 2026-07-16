from vision_ai.core.registry import default_registry
from vision_ai.detectors.license_plate.detector import PlateDetector

default_registry.register("license_plate", lambda config, engine: PlateDetector(config, engine))
