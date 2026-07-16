"""Pure geometry helpers used by detector preprocess/postprocess steps."""

from __future__ import annotations

import numpy as np


def clip_xyxy(boxes: np.ndarray, image_w: int, image_h: int) -> np.ndarray:
    """Clip an (N, 4) array of x1,y1,x2,y2 boxes to image bounds in place-safe fashion."""
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, image_w)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, image_h)
    return clipped


def scale_boxes(boxes: np.ndarray, from_shape: tuple[int, int], to_shape: tuple[int, int]) -> np.ndarray:
    """Rescale (N, 4) xyxy boxes from one (h, w) image shape to another."""
    from_h, from_w = from_shape
    to_h, to_w = to_shape
    scale_x, scale_y = to_w / from_w, to_h / from_h
    scaled = boxes.copy().astype(np.float64)
    scaled[:, [0, 2]] *= scale_x
    scaled[:, [1, 3]] *= scale_y
    return scaled
