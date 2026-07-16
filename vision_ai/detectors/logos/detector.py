"""Logo detection — scaffolded, not yet implemented.

# TODO: implement — needs a custom-trained logo model; add
# weights/logos/manifest.yaml to activate.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class LogoDetector(YOLODetector):
    name = "logos"
