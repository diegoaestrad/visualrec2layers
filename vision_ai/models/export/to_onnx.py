"""Export a detector's Ultralytics weights to ONNX.

Used by ``scripts/export_model.py``. Writes the resulting ``.onnx`` file
next to the source weights and expects the caller to register it as a new
variant in that detector's ``weights/<name>/manifest.yaml``.
"""

from __future__ import annotations

from pathlib import Path


def export_to_onnx(weights_path: Path, image_size: int = 640, half: bool = False) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    exported = model.export(format="onnx", imgsz=image_size, half=half)
    return Path(exported)
