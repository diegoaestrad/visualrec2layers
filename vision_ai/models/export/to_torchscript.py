"""Export a detector's weights to TorchScript (optional extra backend)."""

from __future__ import annotations

from pathlib import Path


def export_to_torchscript(weights_path: Path, image_size: int = 640) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    exported = model.export(format="torchscript", imgsz=image_size)
    return Path(exported)
