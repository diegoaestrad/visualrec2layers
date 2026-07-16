from vision_ai.core.registry import default_registry
from vision_ai.detectors.face.detector import FaceDetector

default_registry.register("face", lambda config, engine: FaceDetector(config, engine))
