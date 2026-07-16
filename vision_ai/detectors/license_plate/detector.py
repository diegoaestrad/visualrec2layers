"""License plate detection — scaffolded, not yet implemented.

# TODO: implement — needs a plate-specific YOLO model (not in stock COCO
# weights); add weights/license_plate/manifest.yaml to activate. Intended to
# run scoped ``within: vehicle`` per config/pipelines/full_surveillance.yaml.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class PlateDetector(YOLODetector):
    name = "license_plate"
