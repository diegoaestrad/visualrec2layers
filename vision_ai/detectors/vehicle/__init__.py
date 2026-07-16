from vision_ai.core.registry import default_registry
from vision_ai.detectors.vehicle.detector import VehicleDetector

default_registry.register("vehicle", lambda config, engine: VehicleDetector(config, engine))
