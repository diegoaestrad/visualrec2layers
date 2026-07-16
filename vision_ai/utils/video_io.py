"""Frame decode helpers backing the video ``FrameSource`` implementations."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from vision_ai.core.exceptions import FrameSourceError


def open_capture(source: str | int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise FrameSourceError(f"failed to open video source: {source}")
    return capture


def iter_frames(capture: cv2.VideoCapture) -> Iterator[np.ndarray]:
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame
