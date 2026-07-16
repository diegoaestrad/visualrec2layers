"""Person detection — filters a COCO-pretrained YOLO11 model to the 'person' class.

No overrides of preprocess/infer/postprocess are needed: ``YOLODetector``
already encapsulates load/preprocess/infer/postprocess for every YOLO-backed
detector, so a separate ``model_loader.py``/``preprocess.py``/``postprocess.py``
would just be indirection with nothing person-specific in them.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class PersonDetector(YOLODetector):
    name = "person"
