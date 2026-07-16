"""Fetch weights referenced by a detector's manifest, downloading if missing.

For 'person' this triggers Ultralytics' own asset downloader: instantiating
``YOLO("<weights_root>/person/yolo11n.pt")`` downloads the official COCO
checkpoint straight to that path if it isn't already there.
"""

from __future__ import annotations

from pathlib import Path

from vision_ai.core.logger import get_logger
from vision_ai.core.model_registry import ModelRegistry

_logger = get_logger("vision_ai.scripts.download_weights")


def download_weights(weights_root: Path, detector_name: str, variant: str | None = None) -> Path:
    registry = ModelRegistry(weights_root)
    handle = registry.resolve(detector_name, variant=variant)
    if handle.path.exists():
        _logger.info("weights for '%s' already present at %s", detector_name, handle.path)
        return handle.path

    if handle.backend != "ultralytics":
        raise NotImplementedError(
            f"automatic download is only implemented for the 'ultralytics' backend, got '{handle.backend}'"
        )

    from ultralytics import YOLO

    handle.path.parent.mkdir(parents=True, exist_ok=True)
    _logger.info("downloading weights for '%s' to %s", detector_name, handle.path)
    YOLO(str(handle.path))  # triggers Ultralytics' own asset download to this exact path
    return handle.path
