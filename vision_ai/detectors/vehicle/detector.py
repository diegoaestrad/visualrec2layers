"""Vehicle detection — scaffolded, not yet implemented.

# TODO: implement — a COCO-pretrained YOLO11 model already covers
# car/truck/bus/motorcycle; add weights/vehicle/manifest.yaml (can reuse the
# same weight file as person/, filtered via class_filter) to activate.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class VehicleDetector(YOLODetector):
    name = "vehicle"
