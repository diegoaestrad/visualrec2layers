"""Common frame-source abstraction so images and video/streams feed the same Pipeline.

RTSP reconnect/backoff logic lives entirely inside ``RTSPSource`` so neither
``Pipeline`` nor ``StreamService`` need reconnection awareness — a
dropped-and-recovered stream just resumes yielding ``FrameSourceItem``s.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from vision_ai.core.exceptions import FrameSourceError
from vision_ai.core.logger import get_logger
from vision_ai.utils.image_io import read_image
from vision_ai.utils.video_io import iter_frames, open_capture

_logger = get_logger("vision_ai.core.frame_source")


@dataclass(slots=True)
class FrameSourceItem:
    image: np.ndarray
    timestamp: float
    frame_index: int
    source_id: str


class FrameSource(ABC):
    @abstractmethod
    def __iter__(self) -> Iterator[FrameSourceItem]: ...

    def close(self) -> None:
        pass

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class SingleImageSource(FrameSource):
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[FrameSourceItem]:
        image = read_image(self.path)
        yield FrameSourceItem(image=image, timestamp=time.time(), frame_index=0, source_id=str(self.path))


class ImageDirectorySource(FrameSource):
    def __init__(self, directory: Path | str, extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")) -> None:
        self.directory = Path(directory)
        self.extensions = extensions

    def __iter__(self) -> Iterator[FrameSourceItem]:
        paths = sorted(p for p in self.directory.iterdir() if p.suffix.lower() in self.extensions)
        for index, path in enumerate(paths):
            yield FrameSourceItem(image=read_image(path), timestamp=time.time(), frame_index=index, source_id=str(path))


class VideoFileSource(FrameSource):
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._capture = None

    def __iter__(self) -> Iterator[FrameSourceItem]:
        self._capture = open_capture(str(self.path))
        for index, frame in enumerate(iter_frames(self._capture)):
            yield FrameSourceItem(image=frame, timestamp=time.time(), frame_index=index, source_id=str(self.path))

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class WebcamSource(FrameSource):
    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._capture = None

    def __iter__(self) -> Iterator[FrameSourceItem]:
        self._capture = open_capture(self.device_index)
        for index, frame in enumerate(iter_frames(self._capture)):
            yield FrameSourceItem(
                image=frame, timestamp=time.time(), frame_index=index,
                source_id=f"webcam:{self.device_index}",
            )

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class RTSPSource(FrameSource):
    """RTSP stream source with reconnect/backoff — resumes transparently after a drop."""

    def __init__(self, url: str, max_reconnect_attempts: int = 5, backoff_seconds: float = 2.0) -> None:
        self.url = url
        self.max_reconnect_attempts = max_reconnect_attempts
        self.backoff_seconds = backoff_seconds
        self._capture = None

    def __iter__(self) -> Iterator[FrameSourceItem]:
        frame_index = 0
        attempts = 0
        while attempts <= self.max_reconnect_attempts:
            try:
                self._capture = open_capture(self.url)
                attempts = 0  # reset backoff after a successful (re)connect
                for frame in iter_frames(self._capture):
                    yield FrameSourceItem(image=frame, timestamp=time.time(), frame_index=frame_index, source_id=self.url)
                    frame_index += 1
                _logger.warning("RTSP stream '%s' ended, attempting reconnect", self.url)
            except FrameSourceError as exc:
                _logger.warning("RTSP stream '%s' failed: %s", self.url, exc)
            attempts += 1
            time.sleep(self.backoff_seconds)
        raise FrameSourceError(f"RTSP stream '{self.url}' failed after {self.max_reconnect_attempts} reconnect attempts")

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
