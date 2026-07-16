"""Animal detection — scaffolded, not yet implemented.

# TODO: implement — a COCO-pretrained YOLO11 model already covers common
# animal classes (dog, cat, horse, bird, ...); add weights/animals/manifest.yaml
# (can reuse the same weight file as person/, filtered via class_filter) to activate.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class AnimalDetector(YOLODetector):
    name = "animals"
