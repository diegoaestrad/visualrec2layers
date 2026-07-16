"""Face detection — scaffolded, not yet implemented.

# TODO: implement — train/source a face-detection YOLO model and add
# weights/face/manifest.yaml. Until then this detector self-registers (so
# the plugin/scoping mechanism is provable end-to-end) but is disabled by
# default in config/detectors/face.yaml; calling detect() on it raises a
# clear ModelLoadError because no manifest exists yet.
"""

from __future__ import annotations

from vision_ai.detectors.yolo_base import YOLODetector


class FaceDetector(YOLODetector):
    name = "face"
