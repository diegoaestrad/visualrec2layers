"""Convert a detector's weights to ONNX/TensorRT/TorchScript. Thin wrapper around ``models/export``."""

from __future__ import annotations

from pathlib import Path


def export_model(weights_path: Path, target_format: str, image_size: int = 640, half: bool = False) -> Path:
    if target_format == "onnx":
        from vision_ai.models.export.to_onnx import export_to_onnx
        return export_to_onnx(weights_path, image_size=image_size, half=half)
    if target_format == "tensorrt":
        from vision_ai.models.export.to_tensorrt import export_to_tensorrt
        return export_to_tensorrt(weights_path, image_size=image_size, half=half)
    if target_format == "torchscript":
        from vision_ai.models.export.to_torchscript import export_to_torchscript
        return export_to_torchscript(weights_path, image_size=image_size)
    raise ValueError(f"unknown export target '{target_format}'")
