"""Export a detector's weights to a TensorRT engine.

TensorRT ``.engine`` files are GPU-architecture- and driver/TensorRT-version
specific — this must run on (or be cross-compiled precisely for) each
target deployment's exact GPU. Record the build environment in the
resulting manifest entry so ``ModelRegistry`` can refuse a mismatched
engine at load time rather than crashing inside TensorRT.
"""

from __future__ import annotations

from pathlib import Path

from vision_ai.core.exceptions import DeviceUnsupportedError


def export_to_tensorrt(weights_path: Path, image_size: int = 640, half: bool = True) -> Path:
    import torch

    if not torch.cuda.is_available():
        raise DeviceUnsupportedError("TensorRT export requires a CUDA-capable machine")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    exported = model.export(format="engine", imgsz=image_size, half=half)
    return Path(exported)
