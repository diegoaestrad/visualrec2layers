from vision_ai.core.registry import default_registry
from vision_ai.detectors.ocr.detector import OCRDetector

default_registry.register("ocr", lambda config, engine: OCRDetector(config, engine))
