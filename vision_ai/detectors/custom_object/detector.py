"""Generic user-supplied-weights detector — class filter and weights fully config-driven.

# TODO: implement — set config/detectors/custom_object.yaml's ``weights`` to
# a manifest variant under a ``weights/custom_object/`` directory you create,
# and ``class_filter`` to the classes your custom model was trained on.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class CustomObjectDetector(YOLODetector):
    name = "custom_object"
