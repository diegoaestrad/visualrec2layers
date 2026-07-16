from vision_ai.core.registry import default_registry
from vision_ai.detectors.traffic_signs.detector import TrafficSignDetector

default_registry.register("traffic_signs", lambda config, engine: TrafficSignDetector(config, engine))
