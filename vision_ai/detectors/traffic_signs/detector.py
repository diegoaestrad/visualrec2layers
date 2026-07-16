"""Traffic sign detection — scaffolded, not yet implemented.

# TODO: implement — needs a traffic-sign-specific YOLO model; add
# weights/traffic_signs/manifest.yaml to activate.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class TrafficSignDetector(YOLODetector):
    name = "traffic_signs"
