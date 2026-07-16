"""Safe image read/write helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vision_ai.core.exceptions import VisionAIError


def read_image(path: Path | str) -> np.ndarray:
    """Read an image as BGR ``np.ndarray`` (OpenCV convention). Raises on failure."""
    path = Path(path)
    if not path.exists():
        raise VisionAIError(f"image not found: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise VisionAIError(f"failed to decode image: {path}")
    return image


def write_image(path: Path | str, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise VisionAIError(f"failed to write image: {path}")
